# How our detector did on each validation scan

From the saved evaluation run (`results/runs/combined_val.npz`, official threshold). "Detected" means the alarm came at most 10 lines after the true onset.

| Outcome | Scans |
| --- | ---: |
| detected (alarm within 10 lines) | 23 |
| hard: caught late (more than 10 lines) | 10 |
| hard: missed (no alarm) | 6 |
| hard: alarm before the onset | 1 |
| clean scan, correctly no alarm | 9 |
| clean scan, false alarm | 1 |

| Scan | True type | px (nm) | Sample | True onset | Our alarm | Delay | Outcome | Type named |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| scan_val_007 | debris pickup | 1 | kinetoplast_DNA | 318 | 319 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_008 | double tip | 1 | geometric | 624 | 628 | 4 | detected (alarm within 10 lines) | double tip |
| scan_val_009 | debris pickup | 5 | bacteria | 512 | 513 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_015 | debris pickup | 5 | grating | 114 | 114 | 0 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_017 | debris pickup | 5 | pores | 873 | 874 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_018 | double tip | 1 | grating | 846 | 847 | 1 | detected (alarm within 10 lines) | double tip |
| scan_val_020 | abrupt fracture | 5 | pores | 862 | 863 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_021 | gradual blunting | 1 | grating | 831 | 838 | 7 | detected (alarm within 10 lines) | gradual blunting |
| scan_val_022 | debris pickup | 1 | grating | 578 | 579 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_023 | double tip | 1 | linear_fibers | 751 | 752 | 1 | detected (alarm within 10 lines) | double tip |
| scan_val_029 | abrupt fracture | 1 | grating | 185 | 186 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_030 | debris pickup | 1 | beads | 755 | 756 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_031 | double tip | 1 | bacteria | 715 | 716 | 1 | detected (alarm within 10 lines) | double tip |
| scan_val_032 | abrupt fracture | 1 | beads | 801 | 802 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_034 | gradual blunting | 5 | grating | 206 | 215 | 9 | detected (alarm within 10 lines) | gradual blunting |
| scan_val_038 | abrupt fracture | 1 | linear_fibers | 710 | 711 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_040 | abrupt fracture | 5 | bacteria | 120 | 121 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_042 | abrupt fracture | 5 | grating | 340 | 341 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_043 | abrupt fracture | 1 | pores | 849 | 850 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_045 | abrupt fracture | 1 | circular_fibers | 724 | 725 | 1 | detected (alarm within 10 lines) | abrupt fracture |
| scan_val_046 | double tip | 5 | beads | 528 | 529 | 1 | detected (alarm within 10 lines) | double tip |
| scan_val_048 | double tip | 5 | bacteria | 909 | 910 | 1 | detected (alarm within 10 lines) | double tip |
| scan_val_049 | debris pickup | 1 | circular_fibers | 756 | 757 | 1 | detected (alarm within 10 lines) | debris pickup |
| scan_val_004 | gradual blunting | 5 | circular_fibers | 840 | 909 | 69 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_006 | gradual blunting | 1 | kinetoplast_DNA | 182 | 312 | 130 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_010 | gradual blunting | 1 | circular_fibers | 495 | 601 | 106 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_012 | debris pickup | 5 | linear_fibers | 376 | 420 | 44 | hard: caught late (more than 10 lines) | debris pickup |
| scan_val_014 | gradual blunting | 5 | linear_fibers | 654 | 996 | 342 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_028 | abrupt fracture | 5 | linear_fibers | 507 | 640 | 133 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_033 | gradual blunting | 5 | beads | 895 | 920 | 25 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_039 | gradual blunting | 1 | pores | 626 | 746 | 120 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_044 | gradual blunting | 5 | pores | 802 | 872 | 70 | hard: caught late (more than 10 lines) | gradual blunting |
| scan_val_047 | double tip | 5 | linear_fibers | 508 | 769 | 261 | hard: caught late (more than 10 lines) | double tip |
| scan_val_000 | abrupt fracture | 5 | dna | 805 | - | - | hard: missed (no alarm) | - |
| scan_val_011 | double tip | 5 | kinetoplast_DNA | 399 | - | - | hard: missed (no alarm) | - |
| scan_val_026 | double tip | 5 | circular_fibers | 493 | - | - | hard: missed (no alarm) | - |
| scan_val_027 | debris pickup | 1 | bacteria | 743 | - | - | hard: missed (no alarm) | - |
| scan_val_036 | double tip | 1 | circular_fibers | 326 | - | - | hard: missed (no alarm) | - |
| scan_val_041 | gradual blunting | 1 | bacteria | 555 | - | - | hard: missed (no alarm) | - |
| scan_val_003 | debris pickup | 5 | geometric | 679 | 437 | -242 | hard: alarm before the onset | double tip |
| scan_val_002 | clean | 1 | dna | - | - | - | clean scan, correctly no alarm | - |
| scan_val_005 | clean | 1 | bacteria | - | - | - | clean scan, correctly no alarm | - |
| scan_val_013 | clean | 5 | circular_fibers | - | - | - | clean scan, correctly no alarm | - |
| scan_val_016 | clean | 1 | beads | - | - | - | clean scan, correctly no alarm | - |
| scan_val_019 | clean | 5 | grating | - | - | - | clean scan, correctly no alarm | - |
| scan_val_024 | clean | 5 | pores | - | - | - | clean scan, correctly no alarm | - |
| scan_val_025 | clean | 5 | beads | - | - | - | clean scan, correctly no alarm | - |
| scan_val_035 | clean | 1 | linear_fibers | - | - | - | clean scan, correctly no alarm | - |
| scan_val_037 | clean | 1 | circular_fibers | - | - | - | clean scan, correctly no alarm | - |
| scan_val_001 | clean | 5 | bacteria | - | 168 | - | clean scan, false alarm | double tip |
