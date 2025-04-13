# Hai env mới cho bài toán chọn chung can thiệp A và theo dõi M

Cả hai giữ nguyên formulation SSCO chung: chốt `(A_t, M_t)` trước khi thấy kết quả ngày, `M_t ⊆ U(A_t)`,
`c(A_t) + λ|M_t| ≤ k_t`, luật nhóm `θ` ẩn và cố định trong episode, mục tiêu duy nhất là tổng reward.
Mua báo cáo không đổi trạng thái vật lý hay reward. `reveal=False` vẫn trừ tiền nhưng giấu báo cáo.

## 1. Phân phối hàng, nhu cầu bị che (`stock.py`)

- **Instance:** 40 cửa hàng, 8 khu, 4 nhóm công khai, `T=10`, `K=40`.
- **Ẩn:** mỗi nhóm có một trong 3 luật phân bố mức cầu. Mỗi cửa hàng có mức cầu cố định, trung bình 2, 6 hoặc 14 đơn vị/ngày.
- **A:** chọn cửa hàng và số thùng `q_i ∈ {1,…,4}`, mỗi thùng 4 đơn vị. Hàng không để sang ngày sau.
- **Chi phí:** 1 cho mỗi khu có giao + 0,5 mỗi cửa hàng + 0,5 mỗi thùng. Phí khu chung làm các lựa chọn phụ thuộc nhau.
- **Reward:** `Σ min(D_ti, 4 q_i)`, với `D_ti ~ Poisson(mức cầu)`.
- **Miễn phí (Y):** số đã bán tại nơi có giao. Bán hết thì chỉ biết `D_ti ≥ 4 q_i`.
- **Phải mua (Z):** nhu cầu thật của mọi cửa hàng trong khu của điểm được theo dõi (`scope="zone"`).
  Bản `scope="store"` chỉ báo cáo đúng cửa hàng đó.

## 2. Điều trị theo cụm dân cư (`treatment.py`)

- **Instance:** 40 thôn trên bản đồ, nối với các thôn gần nhất, 4 nhóm công khai, `T=12`, `K=72`.
- **Ẩn:** mức nhiễm từng thôn (0–3), thay đổi theo ngày. Mỗi nhóm có xác suất tăng một mức mỗi ngày là 0,05, 0,2 hoặc 0,5.
- **A:** tập thôn được điều trị, mỗi thôn tốn 1.
- **Chuyển tiếp:** thôn được điều trị về mức 0 với xác suất 0,9. Sau đó mọi thôn có thể tăng một mức;
  xác suất tăng giảm tối đa 60% theo tỷ lệ hàng xóm được điều trị cùng ngày.
- **Reward:** trừ tổng số ca báo cáo trong ngày.
- **Miễn phí (Y):** số ca báo cáo của mọi thôn, `Poisson(0,1 × gánh nặng)`, gánh nặng theo mức là 0, 1, 3, 6.
- **Phải mua (Z):** số dương tính trên 20 mẫu tại thôn được theo dõi và các hàng xóm. Hai đội trùng vùng dùng chung một bản ghi.

Mọi tham số là giả định thiết kế, chưa hiệu chỉnh theo dữ liệu thật.

## 3. Kiểm tra ba nhánh

Bộ lọc Bayes chính xác và cùng một planner tham lam được dùng cho mọi nhánh, chia ngân sách đều theo số ngày còn lại.
K = giữ tiền, H = trả tiền nhưng bị giấu báo cáo, R = trả tiền và được xem.
`first` mua ở mọi điểm trong ngày 1. `half` mua mỗi ngày ở nửa số điểm có độ bất định cao hơn.

Kết quả trên 400 seed mới (800000–800399), khoảng tin cậy bootstrap 95%:

| Env | λ | Cách mua | R − H: báo cáo có ích? | R − K: đáng tiền? |
|---|---:|---|---:|---:|
| Điều trị | 0,1 | half | +7,05 [6,46; 7,66] | **+4,28 [3,64; 4,92]** |
| Điều trị | 0,25 | first | +2,34 [1,80; 2,89] | +0,41 [−0,17; 0,99] |
| Điều trị | 0,25 | half | +6,73 [6,07; 7,38] | +0,04 [−0,68; 0,76] |
| Điều trị | 0,5 | first | +2,47 [1,91; 3,04] | −0,55 [−1,12; 0,05] |
| Phân phối | 0,1 | half | +5,11 [3,69; 6,48] | +1,10 [−0,25; 2,55] |
| Phân phối | 0,25 | first | +2,96 [1,79; 4,11] | +0,22 [−1,09; 1,48] |
| Phân phối | 0,5 | first | +5,23 [4,03; 6,46] | +0,20 [−1,15; 1,57] |

Mốc tham chiếu trên 200 seed (700000–700199):

| Env | Giữ tiền | Chi sớm | Báo cáo miễn phí | Biết luật và trạng thái |
|---|---:|---:|---:|---:|
| Phân phối, K=40 | 139,4 | 118,1 | 143,9 | 152,7 |
| Điều trị, K=72 | −60,6 | −87,4 | −50,4 | −42,7 |

**Giới hạn cần nhớ**

- Cấu hình mặc định được chọn sau khi xem lượt chạy đầu. Bản đầu (`scope="store"`, tỷ lệ báo cáo 0,5) có R − K ≤ 0 ở mọi ô.
  Các ô trong bảng cũng được chọn từ lượt 200 seed, rồi mới chạy lại trên seed mới.
- Với `K=36` (điều trị) hoặc `K=80` (phân phối), không ô nào có R − K dương rõ ràng.
- Planner chọn A trước rồi mới chọn M. Phép thử này **chưa** cho thấy chọn chung tốt hơn chọn lần lượt.
- Planner là heuristic, nên R − K âm không chứng minh policy tối ưu sẽ không mua.
- Chưa có policy học nào được train trên hai env này.

## 4. Chạy lại

```powershell
python -m unittest discover -s tests -p test_joint_envs.py
python -m JointEnvs.check
python -m JointEnvs.check --seed 800000 --episodes 400
```

Lệnh thứ hai ghi `results/joint_envs/{episodes,summary}.csv`. Lệnh thứ ba ghi đè hai file đó; thêm `--out` để giữ cả hai.
Bộ lọc trong `StockFilter` và `TreatmentFilter` là đối chứng có kiến thức mô hình, không đưa vào policy học.
