# Định nghĩa bài toán chung

Mọi env và mọi phương pháp trong repo phải bám theo file này. Env mới chỉ được chọn các thành phần ở mục 2,
không được đổi các quy tắc ở mục 1. Muốn mở rộng thì sửa file này trước, rồi kiểm tra lại cả bốn env.

Bản gốc là "SSCO with Joint Intervention and Monitoring". File này giữ nguyên bản gốc và viết rõ thêm ba điểm:
luật ẩn theo nhóm (1.1), dạng của hành động (1.2) và reward tách theo đối tượng (1.5).

## 1. Bài toán

### 1.1. Đầu episode

- Instance công khai `I = (G, x, T, K)`: tập đối tượng `V`, quan hệ và thuộc tính công khai, thời hạn `T`, ngân sách `K`.
- Mỗi đối tượng `v` thuộc một nhóm công khai `x_v`.
- Tự nhiên rút trạng thái đầu `S_1` và luật ẩn `θ = (θ_1, …, θ_m)`, mỗi nhóm một luật.
  `θ` **cố định trong episode** và agent không được thấy.
- `S_t` có thể gồm trạng thái ẩn riêng của từng đối tượng, với phân phối phụ thuộc `θ` của nhóm.

### 1.2. Mỗi ngày

Từ lịch sử công khai `h_t`, agent chốt **cùng lúc, trước khi thấy kết quả**:

```
A_t ∈ F_t(d_t)          can thiệp
M_t ⊆ U(A_t)            các điểm can thiệp được theo dõi
```

- `A_t` là hành động có cấu trúc: tập, tuyến có thứ tự, hoặc tập kèm số lượng nguyên.
- `U(A_t)` là các điểm xuất hiện trong `A_t`. Không được theo dõi ở điểm không can thiệp.
- `F_t(d_t)` là tập hành động hợp lệ tính từ thông tin công khai `d_t`. Giới hạn số điểm mỗi ngày, nếu có, nằm ở đây.
- Được chờ: `A_t = M_t = ∅`.

### 1.3. Ngân sách

```
C(A_t, M_t) = c(A_t) + λ·|M_t| ≤ k_t
k_{t+1} = k_t − C(A_t, M_t),   k_1 = K
```

- Một ngân sách duy nhất cho cả can thiệp và theo dõi. `c` và `λ` công khai.
- Tiền không trừ vào reward. Tiền thừa cuối kỳ không có giá trị.

### 1.4. Chuyển trạng thái và quan sát

```
(S_{t+1}, r_t, Y_{t+1}) ~ P_θ(· | S_t, A_t)
Z_{t+1} ~ O_θ(· | S_t, A_t, S_{t+1}, D_t),   D_t = ⋃_{u ∈ M_t} D(u, S_t, A_t)
```

- `Y` là phản hồi miễn phí. `Z` là báo cáo phải mua.
- Hai điểm theo dõi cùng phủ một đối tượng thì chỉ có **một** bản ghi cho đối tượng đó.
- `M_t` **không** đổi trạng thái vật lý và **không** đổi reward. Nó chỉ đổi thông tin và tiền còn lại.

### 1.5. Reward và mục tiêu

```
r_t = Σ_{v ∈ V} ρ_{t,v} − κ(A_t, d_t)
```

- `ρ_{t,v}` là kết quả của riêng đối tượng `v` trong ngày, **thuộc phản hồi công khai**.
- `κ` là khoản phạt có công thức công khai. Có thể bằng 0.
- `ρ` có thể âm. Một can thiệp tại `u` có thể tác động tới `ρ` của đối tượng khác và của các ngày sau.

Mục tiêu duy nhất, với policy chỉ dùng `h_t`:

```
max E[ Σ_t r_t ]
```

Không cộng thưởng thông tin. Không trừ lại tiền theo dõi. Ở ngày cuối luôn có lời giải tối ưu với `M_T = ∅`.

## 2. Bốn env

| | AIM | RPP | Phân phối hàng | Điều trị |
|---|---|---|---|---|
| Đối tượng `v` | Người trong mạng | Thành phố | Cửa hàng | Làng |
| `A_t` | Tập seed | Tuyến có thứ tự | Cửa hàng và số thùng | Tập làng |
| `c(A_t)` | Số seed | Số điểm ghé | Phí khu + phí dừng + phí thùng | Số làng |
| Trạng thái `S_t` | Ai đã kích hoạt | Giá từng nơi, vị trí hiện tại | Mức cầu từng cửa hàng | Mức nhiễm từng làng |
| Luật ẩn `θ_g` | Ngưỡng và xác suất kích hoạt | Xu hướng và độ biến động giá | Phân bố mức cầu | Tốc độ bệnh tăng |
| `ρ_{t,v}` | 1 nếu `v` mới kích hoạt | Giá thu được tại `v` nếu ghé | Hàng bán được tại `v` | Trừ số ca báo cáo tại `v` |
| `κ` | 0 | Phạt độ dài tuyến và quãng đường | 0 | 0 |
| `Y` miễn phí | Ai đã kích hoạt | Local: giá quanh điểm cuối. Full: mọi giá | Số đã bán nơi có giao | Số ca báo cáo mọi làng |
| `D(u)` | Hàng xóm chưa kích hoạt của `u` | Thành phố trong bán kính quanh `u` | Mọi cửa hàng cùng khu với `u` | Làng `u` và hàng xóm |
| `Z` phải mua | Đã đủ ngưỡng chưa, có nhiễu | Giá mới | Nhu cầu thật trong ngày | Kết quả xét nghiệm mẫu |
| Can thiệp tác động tới | Hàng xóm, lan nhiều ngày | Chính điểm đó | Chính điểm đó | Làng đó, một phần hàng xóm |

RPP Full là đối chứng: `Y` đã chứa mọi thứ trong `Z`, nên không bao giờ cần mua.

**Chỗ code chưa khớp.** RPP hiện chỉ trả tổng reward của tuyến, chưa trả `ρ_{t,v}` từng điểm đã ghé.
Cần bổ sung vào phản hồi miễn phí trước khi dùng phương pháp học theo từng đối tượng, và phải cho mọi phương pháp cùng thấy.

## 3. Được và không được thay đổi

| Được, và phải báo cáo như một cấu hình riêng | Không được |
|---|---|
| `T`, `K`, `λ`, kích thước đồ thị, họ luật ẩn | Cho `θ` đổi giữa episode |
| Giới hạn số điểm mỗi ngày trong `F_t` | Chọn `M_t` sau khi thấy kết quả của ngày |
| Dạng của `Z` và vùng phủ `D(u)` | Theo dõi ở điểm không can thiệp |
| `P_θ` và trạng thái ẩn của một biến thể có tên riêng | Ngân sách riêng cho theo dõi |
| | Thưởng thông tin, hoặc trừ tiền vào reward |
| | Cho policy đọc `θ`, trạng thái ẩn hay seed sinh dữ liệu |

Cấu hình phải được chọn bằng phép đo **không** dùng phương pháp đề xuất, và chốt trước khi chạy test.

## 4. Kiểm tra bắt buộc cho mỗi env

1. `M ⊄ U(A)` hoặc vượt ngân sách thì báo lỗi, và trạng thái không đổi.
2. Cùng `A`, cùng nhiễu, khác `M`: trạng thái và reward giống hệt nhau.
3. Trả tiền mà bị giấu báo cáo: lịch sử chỉ khác nhánh giữ tiền ở số tiền còn lại.
4. Hai điểm theo dõi trùng vùng chỉ cho một bản ghi mỗi đối tượng.
5. Đổi `θ` hoặc trạng thái ẩn mà không đổi phản hồi thì quan sát của policy không đổi.
6. `Σ_v ρ_{t,v} − κ` bằng đúng reward của ngày.

## 5. Yêu cầu với phương pháp

Một phương pháp chỉ được dùng `h_t`, `c`, `λ`, `κ`, `F_t` và vùng phủ công khai. Phần riêng của từng env chỉ gồm:

- **đặc trưng công khai** của mỗi đối tượng,
- **solver** tạo `A` khả thi từ điểm số,
- **heuristic nền** để xuất phát.

Cách học, cách chấm cặp `(A, M)` và cách định giá báo cáo phải giống nhau ở mọi env.
