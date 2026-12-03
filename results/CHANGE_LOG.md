# Change log

## 2026-12-03 — Phase 0, step 0.4 disk target (before any simulation)
- Plan target: >=100 GB free. Measured: WSL vhdx (distro "Ubuntu", 24.04) lives on C:, host C: has 71 GB free.
- Change: step 0.4 target set to ">=70 GB free on the host drive holding the WSL disk".
- Reason: estimated total project data < 15 GB when the bank stores only 1 kHz LFP + features + parameters (300k x 5 s x 1 kHz x 4 B = 6 GB).
- Compensating rules (pre-registered): simulation bank <= 40 GB; no spike trains or membrane voltages in the bank; `df -h /mnt/c` checked at every phase lock.
