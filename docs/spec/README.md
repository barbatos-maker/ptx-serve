# barbatos-serve 현재 명세 (SSOT)

## 1. 타깃 하드웨어 고정 계약 (`barbatos` CT211)
- **GPU:** `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB × 2`, Blackwell `sm_120a`, CUDA 13.3, PCIe Gen5 x8 `PHB` P2P, 합산 VRAM 대역폭 `896 GB/s`).
- **CPU:** `AMD Ryzen 9 7950X3D` (CT211 `12 cores`, AVX-512F/BW/VL/VNNI/BF16, `128 MiB` L3).
- **RAM:** CT211 cgroup 한도 `32 GiB` (`swap 512 MiB`). 호스트 총 `42 GiB`.
- **Storage:** `/data` (NVMe `ssd/testbed`), `/hdd` (ZFS HDD, ARC 상한 `4 GiB` → 대용량 CPU 오프로드 가중치는 `mmap` 금지, 익명 RAM 상주).
- **S3 절전 안전 불변식:** 호스트 `/var/tmp` 여유 `~28 GiB` < 총 VRAM `31.85 GiB`. `POST /sleep?level=1` 완료 시 GPU당 VRAM `<= 1,024 MiB` 및 CT211 RAM `<= 28 GiB`를 반드시 만족해야 `SLEEPING` 상태로 전이한다.

## 2. 명시적 상태 머신 계약 (`system-state-audit.md` 교훈 반영)
- 상태: `Idle | Loading | Ready | Draining | Sleeping | Waking | Faulted`
- 모든 전이는 단조 증가 `epoch: u64`와 명시적 사유를 기록한다.
- `GET /v1/engine/state`는 현재 상태, `epoch`, 로드된 모델 ID·경로·양자화·엔진 Git 리비전, 활성 요청 수, GPU별 VRAM 실측, 프로세스 RSS, 최근 오류를 JSON으로 반환한다.
- `vllm-pre-suspend.sh` 호환 엔드포인트: `GET /is_sleeping`, `POST /sleep?level=1`, `POST /wake_up`, `GET /health`.

## 3. 세부 명세 링크
- 하드웨어 마이크로벤치: `hw-microbench.md`
- Inkling-2-Mini + DFlash2 수학·텐서 명세: `inkling2-math-spec.md`
- Qwen4-35B-A3B + DFlash2 + PLE 명세: `qwen4-math-spec.md` (Phase 2)
- Mistral NemoChonk-95B 하이브리드 명세: `nemochonk-math-spec.md` (Phase 3)
