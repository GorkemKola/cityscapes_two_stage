# Training Comparison Summary

## Overall Metrics

| Approach | mIoU | Pixel Acc | Mean Acc | Freq-W IoU |
|----------|------|-----------|----------|------------|
| stage2 | 0.5594 | 0.9160 | 0.6459 | 0.8536 |
| baseline | 0.4888 | 0.8614 | 0.7384 | 0.7974 |
| boundary | 0.5519 | 0.9136 | 0.6409 | 0.8492 |

**Best Approach:** stage2 (mIoU: 0.5594)


## Per-Class IoU

| Class |stage2 | baseline | boundary | Best |
|-------|------|------|------|------|
| road | **0.9546** | 0.9158 | 0.9507 | stage2 |
| sidewalk | **0.6882** | 0.5817 | 0.6616 | stage2 |
| building | **0.8502** | 0.7923 | 0.8483 | stage2 |
| wall | **0.5207** | 0.4235 | 0.4904 | stage2 |
| fence | **0.3943** | 0.2703 | 0.3785 | stage2 |
| pole | 0.2480 | 0.1943 | **0.2572** | boundary |
| traffic light | 0.2749 | 0.1800 | **0.2813** | boundary |
| traffic sign | **0.4151** | 0.3463 | 0.3892 | stage2 |
| vegetation | 0.8675 | 0.8021 | **0.8678** | boundary |
| terrain | **0.5907** | 0.4509 | 0.5531 | stage2 |
| sky | **0.9070** | 0.8761 | 0.8984 | stage2 |
| person | 0.4873 | 0.4562 | **0.4949** | boundary |
| rider | 0.1878 | **0.2185** | 0.1825 | baseline |
| car | **0.8579** | 0.7866 | 0.8538 | stage2 |
| truck | 0.5210 | 0.3415 | **0.5909** | boundary |
| bus | **0.6164** | 0.4767 | 0.5951 | stage2 |
| train | **0.5336** | 0.4685 | 0.4517 | stage2 |
| motorcycle | 0.2033 | **0.2361** | 0.2241 | baseline |
| bicycle | 0.5107 | 0.4703 | **0.5161** | boundary |