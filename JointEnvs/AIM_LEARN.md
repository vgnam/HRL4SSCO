# Phương pháp học trên AIM luật ẩn

Code: `aim_learn.py`, tổng hợp: `aim_learn_report.py`, số đầy đủ: `results/aim_learn/summary.csv`.
Mỗi bản train 1000 ván, 5 seed. Test trên 200 instance mới, dùng một lần sau khi chốt code.
Env: `AimEnv` với `mixes=SHARED`, trùng luật với `IM/Env.py` bản hidden. λ=0,5. Số node kích hoạt, càng cao càng tốt.

| Cấu hình | T, K | Heuristic | Bản học | Hơn heuristic (KTC 95%) | Bayes 60/20/20 | Bản học − Bayes (KTC 95%) |
|---|---|---:|---:|---:|---:|---:|
| A | 20, 10 | 38,9 | 74,4 | +35,5 [30,5; 41,1] | 65,9 | +8,5 [4,1; 13,4] |
| B | 20, 25 | 165,9 | 202,1 | +36,2 [31,5; 40,7] | 192,9 | +9,1 [3,4; 15,4] |
| C | 20, 50 | 319,1 | 340,9 | +21,9 [17,0; 26,8] | 350,4 | −9,5 [−13,8; −5,5] |
| D | 20, 75 | 402,6 | 424,1 | +21,5 [17,7; 25,6] | 432,0 | −7,9 [−11,8; −4,5] |
| E | 10, 50 | 221,3 | 255,8 | +34,5 [31,4; 37,7] | 246,9 | +8,9 [5,4; 12,5] |
| F | 40, 50 | 402,7 | 412,7 | +10,0 [4,9; 15,2] | 426,2 | −13,5 [−18,7; −8,6] |

KTC lấy lại mẫu cả seed train lẫn instance. Cả 30/30 bản train đều hơn heuristic.
Heuristic chi hết ngày đầu. Bayes biết trước họ luật và chỉ là mốc, không phải tối ưu.

## Phần nào tạo ra lợi ích (chênh so với heuristic)

| Bản rút gọn | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| Chọn người đã học, chi hết ngày đầu | +16,9 | +20,2 | +1,9 | +10,1 | +10,9 | −9,4 |
| Chia tiền, chọn người bằng heuristic | −1,8 | −5,4 | −1,4 | +8,9 | −6,9 | −0,1 |
| Chia tiền, giấu phản hồi của nhóm | +7,9 | +7,8 | −9,9 | +2,8 | +0,2 | −10,1 |
| Đầy đủ | +35,5 | +36,2 | +21,9 | +21,5 | +34,5 | +10,0 |

Lợi ích đến từ việc giữ tiền **và** chọn người theo phản hồi của nhóm. Thiếu một trong hai thì mất phần lớn.

## Giới hạn

- **Không mua báo cáo.** Bản học gần như luôn chọn M rỗng, và ép mua thì mất 26–45 node so với không mua.
  AIM luật ẩn không chứng minh được lợi ích của việc chọn chung (A, M).
- **Lịch chia tiền hầu như không được học.** 28/30 bản giữ mặc định 60/20/20.
  Mặc định này lấy từ mốc Bayes có sẵn, nhưng quy tắc giữ mặc định được đặt ra sau khi xem tập phát triển.
- Hồi quy lịch chi cũ kiểm soát theo tỷ lệ kích hoạt cuối ván. Tỷ lệ này phụ thuộc lịch chi nên che mất lợi của việc giữ tiền.
- Chưa so với INTACT, WS-Option trên cùng instance, và chưa có heuristic nào vừa chia tiền vừa dùng phản hồi.

```
python -m JointEnvs.aim_learn --workers 4 --out results/aim_learn
python -m JointEnvs.aim_learn_report --out results/aim_learn
```
