# AIM ngưỡng riêng từng người: báo cáo có đáng mua không?

Chưa train gì. Chỉ dùng bộ lọc Bayes chính xác, một planner so nhiều đề xuất tham lam bằng mô phỏng từ posterior,
và một heuristic công khai. Env theo đúng `FORMULATION.md`. Code: `aim.py`, `aim_check.py`. Test: `tests/test_joint_aim.py`.

## Ba biến thể (n=500, 4 nhóm)

| Tên | Ngưỡng của mỗi người | Luật ẩn của nhóm |
|---|---|---|
| `shared` | Cả nhóm chung một ngưỡng 2, 3 hoặc 4 (AIM gốc) | Ngưỡng và xác suất |
| `personal` | Riêng từng người, 2, 3 hoặc 4 | Phân bố ngưỡng và xác suất |
| `wide` | Riêng từng người, 2, 4 hoặc 7 | Phân bố ngưỡng và xác suất |

`shared` cho trạng thái trùng khít `IM/Env.py` bản hidden ở 600/600 ngày khi dùng cùng số ngẫu nhiên.
Báo cáo `bit`: hôm nay đã đủ ngưỡng chưa, sai 10%. Báo cáo `level`: ngưỡng là mức nào, sai 20%.

## Kết quả xác nhận

T=20, K=50, báo cáo `level`, 240 instance mới (seed 900000–900239), khoảng tin cậy bootstrap 95%. Đơn vị là số node kích hoạt.

| | shared | personal | wide |
|---|---:|---:|---:|
| Bayes, chi hết ngày 1 | 337,1 | 367,9 | 220,3 |
| Bayes, chia 60/20/20 trong 3 ngày, không mua | 358,2 | 371,8 | 229,6 |
| Lợi của việc chia tiền | +21,1 [15,9; 26,7] | +4,0 [0,7; 7,4] | +9,3 [7,0; 11,6] |

Các dòng dưới dùng lịch 60/40, so với cùng lịch mà không mua:

| | shared | personal | wide |
|---|---:|---:|---:|
| Biết hết mọi thứ ẩn từ ngày 2 | +2,9 [0,1; 5,9] | +8,6 [5,6; 11,6] | +9,5 [7,4; 11,5] |
| Báo cáo miễn phí ở mọi seed | +3,8 [1,5; 6,2] | +5,3 [2,8; 8,0] | +4,4 [2,8; 6,0] |
| Mua thật, λ=0,05, nửa số seed | −0,2 [−2,6; 2,3] | −0,9 [−3,4; 1,6] | −0,6 [−2,0; 0,9] |
| Mua thật, λ=0,1, 20% số seed | −0,2 [−2,5; 2,2] | −3,3 [−5,4; −1,2] | 0,0 [−1,3; 1,3] |
| Mua thật, λ=0,25, 20% số seed | −5,2 [−7,8; −2,8] | −8,2 [−10,5; −5,8] | −3,8 [−5,2; −2,5] |
| Heuristic mua, λ=0,05, nửa số seed | −4,7 [−6,0; −3,6] | −3,9 [−5,1; −2,8] | −3,0 [−3,8; −2,3] |

- Báo cáo có thông tin (được xem hơn bị giấu khoảng 4 node), nhưng tiền mua làm mất ít nhất một seed, cũng khoảng 4 node.
- Seed là số nguyên và tiền thừa vô giá trị, nên λ nhỏ vẫn mất trọn một seed.
- So với lịch không mua tốt nhất (60/20/20), không cách mua nào có lãi.

## Giới hạn

- Lượt phát triển (seed 500000–500059) quét ba biến thể, bốn cặp (T, K), hai loại báo cáo và nhiều giá. Báo cáo `bit` chỉ được đo khi miễn phí.
  Ô tốt nhất khi phải trả tiền là `wide`, K=50, +2,4 ± 1,0. Trên instance mới, ô đó về 0,0.
- Planner không tối ưu và chọn A trước, M sau. Policy tốt hơn có thể mua có lãi. Lịch chi là cố định, không thích nghi.
- Bayes biết trước họ luật. Đây là mốc tham chiếu, không phải policy học được.

```powershell
python -m JointEnvs.aim_check --stage confirm --cells T20K50 --reports level --episodes 240 --seed 900000
```
