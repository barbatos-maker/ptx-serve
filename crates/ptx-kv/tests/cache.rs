use ptx_kv::*;

#[test]
fn allocation_is_atomic_and_blocks_are_reused() {
    let pool = BlockPool::new(2);
    let mut seq = PagedKv::new(pool.clone());
    seq.append(16).unwrap();
    let id = seq.block_ids().next().unwrap();
    assert_eq!(
        seq.append(17),
        Err(KvError::Exhausted {
            needed: 2,
            available: 1
        })
    );
    assert_eq!(seq.len(), 16);
    assert_eq!(pool.available(), 1);
    seq.append(1).unwrap();
    seq.truncate_to(1).unwrap();
    assert_eq!(seq.block_ids().collect::<Vec<_>>(), [id]);
    drop(seq);
    let mut pages = pool.allocate(2).unwrap();
    let pin = pages.pop().unwrap();
    let second = pin.clone();
    assert_eq!(pin.ref_count(), 2);
    drop((pin, pages));
    assert_eq!(pool.available(), 1);
    drop(second);
    assert_eq!(pool.available(), 2);
}

#[test]
fn prefix_pinning_branching_and_lru() {
    let pool = BlockPool::new(5);
    let mut tree = RadixCache::new(pool.clone());
    let a = [1; 33];
    let mut b = a;
    b[16] = 2;
    let mut seq = PagedKv::new(pool.clone());
    seq.append(33).unwrap();
    assert_eq!(tree.insert(&a, &seq).unwrap(), 2);
    assert_eq!(tree.insert(&a, &seq).unwrap(), 0);
    assert_eq!(seq.truncate_to(31), Err(KvError::SharedTail));
    drop(seq);
    let mut other = tree.lookup(&b);
    assert_eq!(other.len(), 16);
    other.append(17).unwrap();
    assert_eq!(tree.insert(&b, &other).unwrap(), 1);
    drop(other);
    assert_eq!(tree.blocks(), 3);
    assert_eq!(pool.available(), 2);
    assert_eq!(tree.lookup(&a).len(), 32);
    assert_eq!(tree.evict_lru(1), 1);
    assert_eq!(tree.lookup(&b).len(), 16);
    let pinned = tree.lookup(&a);
    assert_eq!(pinned.len(), 32);
    assert_eq!(tree.evict_lru(2), 0);
    drop(pinned);
    assert_eq!(tree.evict_lru(usize::MAX), 2);
    assert_eq!(pool.available(), 5);
}

#[test]
fn sliding_recycles_whole_pages_with_unaligned_left_edge() {
    for window in [1024, 2048] {
        let n = window / BLOCK_TOKENS;
        let pool = BlockPool::new((n + 1) as u32);
        let mut seq = PagedKv::sliding(pool.clone(), window).unwrap();
        seq.append(window).unwrap();
        let initial = seq.block_ids().collect::<Vec<_>>();
        seq.append(15).unwrap();
        assert_eq!(pool.available(), 0);
        assert_eq!(seq.first_token(), 0);
        seq.append(1).unwrap();
        assert_eq!(seq.first_token(), 16);
        assert_eq!(pool.available(), 1);
        assert_eq!(seq.block_ids().next(), Some(initial[1]));
        assert_eq!(seq.truncate_to(window), Err(KvError::HistoryUnavailable));
        seq.append(2 * window + 3).unwrap();
        assert_eq!(seq.first_token(), seq.len() - window - 3);
        assert_eq!(seq.block_ids().len(), n + 1);
        seq.truncate_to(0).unwrap();
        assert_eq!(pool.available(), n + 1);
    }
}

fn state(step: u8) -> HybridState {
    let mut state = HybridState::default();
    for (layer, kind) in [RecurrentKind::Gdn, RecurrentKind::Ssm, RecurrentKind::Sconv]
        .into_iter()
        .enumerate()
    {
        state.set(layer as u32, kind, vec![step, layer as u8]);
    }
    state
}

#[test]
fn dflash_rollback_restores_all_slots_and_pins_the_window() {
    for accepted in 0..=8 {
        let pool = BlockPool::new(66);
        let mut seq = PagedKv::sliding(pool.clone(), 1024).unwrap();
        seq.append(1038).unwrap();
        seq.set_state(state(0)).unwrap();
        let old = seq.block_ids().collect::<Vec<_>>();
        for i in 1..=8 {
            seq.append_draft(state(i)).unwrap();
        }
        assert_eq!(seq.committed_len(), 1038);
        assert_eq!(seq.first_token(), 0);
        assert_eq!(seq.append(1), Err(KvError::DraftPending));
        assert_eq!(seq.truncate_to(1047), Err(KvError::InvalidLength));
        seq.truncate_to(1038 + accepted).unwrap();
        assert_eq!(seq.state(), &state(accepted as u8));
        assert_eq!(seq.committed_len(), seq.len());
        assert_eq!(seq.first_token(), if accepted < 2 { 0 } else { 16 });
        assert_eq!(
            seq.block_ids().next(),
            Some(old[usize::from(accepted >= 2)])
        );
        assert_eq!(pool.available(), if accepted == 2 { 2 } else { 1 });
    }
}

#[test]
fn host_cache_accounts_replacement_and_sleep_barrier() {
    let mut l2 = HostL2Cache::new(100);
    let key = vec![3; 16];
    let first = L2Entry {
        offset: 0,
        bytes: 80,
    };
    assert_eq!(l2.insert(key.clone(), first).unwrap(), None);
    assert_eq!(l2.insert(vec![2; 16], first), Err(KvError::InvalidL2));
    assert_eq!(
        l2.insert(
            key.clone(),
            L2Entry {
                offset: 12,
                bytes: 25
            }
        )
        .unwrap(),
        Some(first)
    );
    assert_eq!(l2.bytes(), 25);
    assert_eq!(l2.evict_all_l2_for_sleep(), 25);
    assert_eq!(l2.get(&key), None);
    assert_eq!(l2.evict_all_l2_for_sleep(), 0);
}

#[test]
fn cached_pages_cannot_be_relabelled() {
    let pool = BlockPool::new(2);
    let mut tree = RadixCache::new(pool.clone());
    let mut seq = PagedKv::new(pool.clone());
    seq.append(32).unwrap();
    tree.insert(&[1; 32], &seq).unwrap();
    let mut conflicting = [1; 32];
    conflicting[31] = 2;
    assert_eq!(tree.insert(&conflicting, &seq), Err(KvError::InvalidPrefix));
    assert_eq!(tree.lookup(&conflicting).len(), 16);
    drop(seq);
    assert_eq!(tree.evict_lru(2), 2);
    assert_eq!(pool.available(), 2);
}

#[test]
fn out_of_arena_l2_records_are_rejected_atomically() {
    let mut l2 = HostL2Cache::new(128);
    let prefix = vec![7; 16];
    let entry = L2Entry {
        offset: 64,
        bytes: 64,
    };
    l2.insert(prefix.clone(), entry).unwrap();
    for offset in [65, usize::MAX] {
        assert_eq!(
            l2.insert(prefix.clone(), L2Entry { offset, ..entry }),
            Err(KvError::InvalidL2)
        );
        assert_eq!(l2.get(&prefix), Some(entry));
        assert_eq!(l2.bytes(), 64);
    }
}
