# Training Comparison Summary

## Overall Metrics

| Approach | mIoU | Pixel Acc | Mean Acc | Freq-W IoU |
|----------|------|-----------|----------|------------|
| stage1 | 0.4489 | 0.8410 | 0.7005 | 0.7736 |
| stage2 | 0.5035 | 0.8734 | 0.7674 | 0.8108 |
| baseline | 0.4888 | 0.8614 | 0.7384 | 0.7974 |

**Best Approach:** stage2 (mIoU: 0.5035)


## Per-Class IoU

| Class |stage1 | stage2 | baseline | Best |
|-------|------|------|------|------|
| road | 0.9147 | **0.9208** | 0.9158 | stage2 |
| sidewalk | 0.5163 | **0.5946** | 0.5817 | stage2 |
| building | 0.7608 | **0.8055** | 0.7923 | stage2 |
| wall | 0.3161 | **0.4657** | 0.4235 | stage2 |
| fence | 0.2232 | **0.3170** | 0.2703 | stage2 |
| pole | 0.1741 | **0.2351** | 0.1943 | stage2 |
| traffic light | 0.1909 | **0.2045** | 0.1800 | stage2 |
| traffic sign | 0.3048 | **0.3533** | 0.3463 | stage2 |
| vegetation | 0.7680 | **0.8332** | 0.8021 | stage2 |
| terrain | **0.5067** | 0.4778 | 0.4509 | stage1 |
| sky | 0.8504 | **0.8778** | 0.8761 | stage2 |
| person | 0.3776 | **0.4763** | 0.4562 | stage2 |
| rider | 0.1203 | **0.2195** | 0.2185 | stage2 |
| car | 0.7426 | **0.7933** | 0.7866 | stage2 |
| truck | **0.3678** | 0.3562 | 0.3415 | stage1 |
| bus | 0.4434 | **0.5380** | 0.4767 | stage2 |
| train | 0.4391 | 0.4549 | **0.4685** | baseline |
| motorcycle | 0.1322 | 0.1885 | **0.2361** | baseline |
| bicycle | 0.3797 | 0.4540 | **0.4703** | baseline |