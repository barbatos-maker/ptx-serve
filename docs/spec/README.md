# ptx-serve 현재 명세 (SSOT)

## 1. 타깃 하드웨어 고정 계약 (CT211)

- **GPU** — 2× NVIDIA GeForce RTX 5060 Ti 16GB (`16,311 MiB × 2`, Blackwell `sm_120a`, CUDA 13.3, PCIe Gen5 x8 `PHB` P2P, 합산 VRAM 대역폭 `896 GB/s`)
- **CPU** — AMD Ryzen 9 7950X3D (CT211 CCD1 6C/12T, L3 32 MiB, AVX-512F/BW/DQ/VL/VNNI/BF16·F16C)
- **RAM** — CT211 cgroup 한도 32 GiB (swap 512 MiB), 호스트 총 42 GiB
- **Storage** — `/data`는 NVMe (`ssd/testbed`), `/hdd`는 ZFS HDD (ARC 상한 4 GiB). 대용량 CPU 오프로드 가중치는 `mmap`을 금지하고 익명 RAM에 상주시킨다.
- **S3 절전 안전 불변식** — 호스트 `/var/tmp` 여유 약 28 GiB가 총 VRAM 31.85 GiB보다 작다. `POST /sleep?level=1` 완료 시 GPU마다 VRAM이 1,024 MiB 이하이고 CT211 RAM이 28 GiB 이하여야 `Sleeping`으로 전이한다. 설정으로 RAM 상한을 더 낮출 수 있다.

## 2. 명시적 상태 머신 계약

- `Idle → Loading → Ready → Draining → Sleeping → Waking → Ready`가 정상 기동과 절전 경로다. 교체 시 `Draining → Loading`, 실패 시 `Faulted`, 복구 시 `Faulted → Loading`을 사용한다.
- 상태 전이마다 단조 증가하는 `epoch: u64`와 명시적 사유를 기록한다.
- `GET /v1/engine/state`는 현재 상태, `epoch`, 로드된 모델 ID·경로·양자화·매니페스트 리비전, 엔진 Git 리비전, 활성 요청 수, GPU별 VRAM 실측, CT211 RAM, 프로세스 RSS, 최근 오류를 JSON으로 반환한다. 측정 실패 시 `telemetry_error`를 확인한다.
- `vllm-pre-suspend.sh` 호환 엔드포인트는 `GET /is_sleeping`, `POST /sleep?level=1`, `POST /wake_up`, `GET /health`다.

## 3. 세부 명세 링크

| 문서 | 먼저 확인할 내용 |
|---|---|
| [사용·운영 가이드](usage-guide.md) | 빌드, 용량 계획, CLI·설정, 모델별 실행, HTTP/SSE, 절전 및 장애 대응 |
| [아키텍처와 확장 가이드](architecture-and-extension-guide.md) | 요청 수명주기, 파일별 책임, C ABI, 불변식, 패치 절차와 검증 게이트 |
| [하드웨어 마이크로벤치](hw-microbench.md) | 메모리, P2P, 연산, VMM, CPU 실측 기준선 |
| [Inkling-2-Mini](inkling2-math-spec.md) | 루프 모델과 DFlash2의 수학·텐서 계약 |
| [Qwen4-35B-A3B](qwen4-math-spec.md) | GDN, QSA, DFlash2, Layer-2 PLE |
| [Muse-Glimmer 1.0](muse-glimmer-math-spec.md) | RadixArk 혼합 정밀도와 SWA·Global attention |
| [Muse-Glimmer 1.5](muse-glimmer-1.5-math-spec.md) | W4A16, QAT 하이브리드 KV, DFlash2-16과 ATEM |
| [Mistral NemoChonk-95B](nemochonk-math-spec.md) | 하이브리드 모델 설계와 텐서 계약. 현재 네이티브 생성 대상에서 제외 |
