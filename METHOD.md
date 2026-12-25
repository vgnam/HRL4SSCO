# Residual-Joint: hôm nay hành động, mua thông tin, hay để dành tiền?

> **Method chính hiện tại là bản actor-critic trong world model, mô tả ở mục 0.** Các mục 1–9 là bản trước (học giá trị tiền để dành `G`), giữ làm đối chứng.

> **Phương pháp chính là mục 0c.** Mục 0 và 0b dùng bảng luật viết tay, tức đã biết trước cấu trúc của luật ẩn,
> nên không tính là đối thủ và không đưa vào so sánh. Chỉ so với heuristic có sẵn và WS-Option.

## 0. Actor-critic trong world model (`aim_world.py`, `aim_dream.py`)

1. **World model.** Mỗi nhóm thuộc một trong 12 kiểu ẩn. Mỗi kiểu là hai đường cong theo số bạn đã kích hoạt `e`: `p_k(e)` xác suất theo trong ngày, `q_k(e)` xác suất báo cáo ghi "đã đủ". Học bằng EM từ các ván đã chơi.
   Belief về kiểu của mỗi nhóm cập nhật bằng Bayes, từ phản hồi miễn phí và báo cáo đã mua.
2. **Actor**, theo thứ tự của INTACT-RL: `π(b|s)` chi bao nhiêu, `π(z|s,b)` kiểu tác động, `π(m|s,b)` theo dõi bao nhiêu. Bộ giải mã tham lam trên đồ thị biến `(b, z)` thành tập người, dùng đường cong mà belief kỳ vọng.
3. **Critic** `V(s, luật)`. Trong ván tưởng tượng, luật do chính model bốc ra nên critic được xem. Actor chỉ thấy thông tin công khai và belief. Lúc test không dùng critic.
4. **Train.** 300 ván thật chỉ để học world model: 100 ván ngẫu nhiên, 200 ván do actor đang học chơi. PPO cập nhật hoàn toàn trên ván tưởng tượng. Cuối cùng train 3 actor và giữ actor tốt nhất **trong ván tưởng tượng**.

**Agent được cho biết cấu trúc:** người cùng nhóm chung một luật, và phản ứng chỉ phụ thuộc `e`. Không được cho biết ngưỡng, xác suất, số luật hay độ sai của báo cáo.

**Khác INTACT-RL:** policy học trong world model thay vì trên env; có belief về luật ẩn; có mua báo cáo; bộ giải mã dựa trên model thay vì mạng.

**Kết quả chính thức** (6 cấu hình, 5 seed train, 200 ván mới mỗi cấu hình; code chốt trước khi chạy):

| Cấu hình | Heuristic `normal-score` | Actor-critic trong world model | Chênh lệch, khoảng tin cậy 95% |
|---|---:|---:|---:|
| A (T=20, K=10) | 38,9 | 84,2 | +45,3 [40,1; 51,1] |
| B (20, 25) | 165,9 | 214,0 | +48,1 [43,0; 53,3] |
| C (20, 50) | 319,1 | 358,8 | +39,8 [34,4; 45,4] |
| D (20, 75) | 402,6 | 423,8 | +21,2 [15,4; 26,6] |
| E (10, 50) | 221,3 | 249,0 | +27,7 [15,5; 36,2] |
| F (40, 50) | 402,7 | 420,8 | +18,2 [8,3; 27,2] |
| **Trung bình** | 258,4 | **291,8** | **+33,4 [30,3; 36,3]** |

Không cập nhật belief: 264,2. Chi hết ngày đầu: 265,6. Cấm mua báo cáo: 292,4, tức báo cáo không có ích ở AIM.
Lịch cố định trên cùng bộ ván: 286,6; nó cao hơn ở D (425,4) và E (254,6).

**Kết quả dev** (B, C, E, 2 seed, 60 ván mỗi cấu hình; đã dùng để chỉnh method nên không phải kết quả chính thức):

| Bản | Điểm | So với heuristic dồn ngày đầu |
|---|---:|---:|
| Heuristic `normal-score` | 243,2 | 0 |
| Một actor (2/6 lần kẹt ở "chi hết ngày đầu") | 271,2 | +28,0 |
| **Tốt nhất trong 3 actor** | **284,5** | **+41,2 [+36,2; +46,5]** |
| Như trên, chi hết ngày đầu | 247,0 | +3,7 |
| Như trên, belief không được cập nhật | 245,8 | +2,5 |
| Lịch cố định (1000 ván thật) | 276,7 | +33,5 |

World model học từ 100–300 ván đoán ngày mai ngang bộ lọc Bayes biết trước họ luật.
Bản này cũng gần như không mua báo cáo.

Phương pháp cho bài toán trong `FORMULATION.md`. Ký hiệu giữ nguyên theo file đó.
`K` luôn là tổng ngân sách của bài toán, cùng với `n` và `T`. Phần "giữ tiền" của phương pháp ký hiệu là `G`.

**Trạng thái:** đã thử trên AIM (ván dev) bản RL học `G` hơn heuristic có sẵn nhưng **chưa hơn** lịch chia tiền cố định. Bản chính là bản RL. Xem mục 8 và 9.
Mục 3.2, 3.4 và 6 mô tả bản Q-learning đầu tiên, đã bị thay vì thua rõ.

## 0b. Cùng method trên RPP, phân phối hàng, điều trị (`worlds.py`, `dream.py`)

Actor, critic, PPO, cách train giữ nguyên. Mỗi bài chỉ thay world model, đặc trưng và bộ giải mã.
Mức chi được chọn theo bội số của nhịp chia đều, vì ba bài này trả thưởng mỗi ngày; AIM chọn theo phần tiền còn lại.
World model biết **cấu trúc** của bài (biến ẩn nào sinh ra số liệu nào), không biết các con số. Nó học bằng cực đại hợp lý.
Env RPP luật ẩn (`rpp.py`) viết theo bảng ở `FORMULATION.md`; các con số của họ luật là giả định thiết kế.

**Baseline học:** `ws_option.py` có WS-Option và Recurrent WS-Option (thêm GRU theo từng đối tượng và nhóm). Khác bản gốc:
reward trong ngày được chia theo kết quả công khai, vì bản gốc chia bằng cách mô phỏng env thật; hai bản này không mua báo cáo.

**Kết quả chính thức** (5 seed train, 200 ván mới mỗi bài):

| Bài | Heuristic tốt nhất | Chia đều, không RL | Đầy đủ | So với heuristic | Lợi ích của việc mua báo cáo |
|---|---:|---:|---:|---:|---:|
| RPP K=20 | 18,66 | 19,06 | **19,28** | +0,62 [0,55; 0,69] | 0 |
| RPP K=40 | 27,70 | 28,10 | **28,88** | +1,19 [1,09; 1,29] | 0 |
| Phân phối K=40 | 123,9 | 141,2 | **156,6** | +32,7 [29,0; 36,7] | +12,0 [7,6; 16,4] |
| Phân phối K=80 | 274,1 | 316,5 | **326,4** | +52,3 [44,3; 60,5] | +0,7 [−1,0; 3,2] |
| Điều trị K=36 | −102,0 | −100,5 | **−92,1** | +10,0 [8,7; 11,1] | +0,3 [−0,7; 1,1] |
| Điều trị K=72 | −66,5 | −62,3 | **−57,1** | +9,4 [8,4; 10,5] | +1,6 [0,7; 2,4] |

**Kết quả dev** (2 seed, 60 ván; code được viết và kiểm tra trên các ván này). `Chia đều` là world model, không có policy học.

| Bài | Heuristic tốt nhất | Bayes biết họ luật, chia đều | Chia đều | Không mua báo cáo | **Đầy đủ** |
|---|---:|---:|---:|---:|---:|
| RPP K=20 | 18,81 | – | 19,14 | 19,41 | **19,41** |
| RPP K=40 | 27,75 | – | 28,22 | 29,03 | **29,03** |
| Phân phối K=40 | 129,3 | 143,8 | 142,1 | 148,3 | **162,4** |
| Phân phối K=80 | 281,8 | 323,1 | 325,0 | 336,2 | **335,6** |
| Điều trị K=36 | −98,9 | −98,4 | −98,8 | −92,0 | **−92,1** |
| Điều trị K=72 | −63,9 | −61,1 | −61,1 | −58,4 | **−56,4** |

## 0c. Phương pháp chính: world model mạng nơ-ron dùng chung (`neural.py`)

Bản ở mục 0 và 0b cần viết tay dạng luật cho từng bài. `neural.py` thay bằng một mạng chung theo Dreamer:
trí nhớ cho từng đối tượng và từng nhóm, biến ẩn ngẫu nhiên theo nhóm (prior/posterior), đầu ra là lớp của tín hiệu quan sát.
Mỗi bài chỉ khai báo tín hiệu và luật công khai (chi phí, tập hợp lệ, cách tính thưởng từ tín hiệu).

Sai số đoán trước một ngày, trên 40 ván chưa thấy (âm log-xác suất mỗi quan sát, thấp hơn là tốt; 1 seed; không có báo cáo mua):

| Bài | Không nhớ gì | Mạng, 300 ván | Mạng, 1000 ván | Bayes | Thu được (300 ván) |
|---|---:|---:|---:|---:|---:|
| Điều trị K=72 | 0,4421 | 0,4286 | 0,4283 | 0,4251 | 79% |
| RPP K=20 | 2,0131 | 1,9211 | – | 1,8357 | 52% |
| Phân phối K=40 | 1,5534 | 1,5207 | 1,4982 | 1,4443 | 30% (1000 ván: 51%) |
| AIM B | 0,0200 | 0,0191 | – | 0,0169 | 29% |

"Thu được" = phần khoảng cách từ "không nhớ gì" (lấy bản tốt hơn trong hai lần chạy) tới Bayes.

**Actor-critic trong mạng** (`neural_dream.py`). Actor và critic đọc trực tiếp trí nhớ của mạng.
Actor chọn mức chi, thêm từng phần tử một (điểm số do mạng học, không có bộ giải viết tay), rồi quyết định mua báo cáo ở từng nơi đã chọn.
Phần chọn phần tử khởi động bằng cách bắt chước heuristic, sau đó học bằng PPO trong ván do mạng tưởng tượng.
300 ván thật chia ba đợt: đợt đầu ngẫu nhiên, hai đợt sau do actor đang học chơi; ván thật chỉ dùng để fit mạng.

Dev, bản đầu, 60 ván, chưa phải kết quả chính thức (RPP, phân phối, điều trị: 2 seed; AIM: 1 seed):

| Bài | Heuristic tốt nhất | Seed 1 | Seed 2 | Trung bình |
|---|---:|---:|---:|---:|
| Phân phối K=40 | 129,3 | 141,1 | 145,2 | **143,1** |
| RPP K=20 | 18,81 | 19,12 | 19,00 | **19,06** |
| Điều trị K=72 | **−63,9** | −59,9 | −70,0 | −64,9 |
| AIM B | 165,2 | 169,1 | – | 169,1 |

Lỗi thấy ở điều trị, seed 2: mua khoảng 22 báo cáo thì mạng tưởng tượng −39,6 nhưng thật là −72,4.
Mạng coi việc quan sát là nguyên nhân làm giảm ca bệnh. AIM: mạng tưởng tượng 242 nhưng thật là 169.
Đang sửa: giấu ngẫu nhiên báo cáo khỏi trí nhớ khi fit, và cho nhiều mạng thay nhau sinh ván.

**Nhãn nhóm là thông tin, không phải giả định "cùng nhóm thì cùng luật".** Dạy lại mạng với nhãn đúng, không nhãn, và nhãn xáo ngẫu nhiên
(sai số đoán ngày mai, thấp hơn là tốt; 1 seed, 300 ván):

| Bài | Nhãn đúng | Không nhãn | Nhãn vô dụng |
|---|---:|---:|---:|
| Điều trị K=72 | 0,4282 | 0,4378 | 0,4381 |
| Phân phối K=40 | 1,5076 | 1,5760 | 1,5785 |
| RPP K=20 | 1,9508 | 2,2643 | 2,2448 |

Nhãn vô dụng không làm mạng tệ hơn không nhãn, tức mạng tự học được nhãn có đáng tin không. Nhưng thiếu nhãn có ích thì phần lớn lợi thế đoán luật mất.

**Bản hiện tại không nhận nhãn nhóm.** Mỗi ngày mạng tự xếp mềm từng đối tượng vào 8 ngăn dựa trên trí nhớ và đặc trưng công khai của nó,
rồi đọc lại điều các ngăn và các đối tượng nối với nó biết. Số ngăn là cỡ của mạng, không phải số nhóm thật.
Các bảng phía trên của mục này là của bản cũ, có dùng nhãn nhóm.

**Điểm của bản không nhãn** (dev, 2 seed, 60 ván, 1000 ván thật; world model và actor thay phiên 8 vòng; chưa phải kết quả chính thức).
Trong ngoặc vuông là chênh so với heuristic tốt nhất, khoảng 95%, lấy mẫu lại cả seed lẫn ván. "Chọn điểm cao nhất" và "bốc theo xác suất" là hai cách chơi cùng một actor.

| Bài | Heuristic | Chọn điểm cao nhất | Bốc theo xác suất |
|---|---:|---:|---:|
| Phân phối K=40 | 129,3 | 149,2 (+19,9 [14,3; 25,4]) | 151,3 (+22,1 [16,3; 27,8]) |
| Điều trị K=72 | −63,9 | −61,7 (+2,2 [−0,1; 4,4]) | −62,7 (+1,3 [−1,6; 3,8]) |
| RPP K=20 | 18,81 | 18,88 (+0,06 [−0,11; 0,25]) | 18,89 (+0,08 [−0,07; 0,23]) |
| AIM B | 165,2 | 156,5 (−8,6 [−14,2; −3,0]) | 164,5 (−0,6 [−8,2; 6,3]) |

Chỉ phân phối thắng rõ. AIM B: cả hai seed tiêu hết ngân sách ngay ngày đầu; chia 8 vòng không hơn 3 vòng (166,3 và 169,0 theo hai cách chơi).
Báo cáo gần như không được mua: khi chọn điểm cao nhất, chỉ 1 trong 8 lượt train có mua (phân phối, seed 1, 1,8 báo cáo mỗi ván).

**4000 ván thật** (dev, 2 seed, còn lại như bảng trên): RPP K=20 18,86 (+0,05 [−0,10; 0,20]); AIM B 162,0 (−3,2 [−12,8; 7,7]), bốc theo xác suất 163,1 (−2,0 [−10,2; 5,3]).
Không bài nào thắng, và sai số đoán ngày mai gần như không đổi so với 1000 ván.

**Vì sao: giấu nhãn thì gần hết thông tin.** Môi trường gán nhóm ngẫu nhiên đều cho từng đối tượng, không có đặc trưng công khai nào khác gợi ra nhóm.
Vì vậy khi giấu nhãn, người biết đúng dạng luật cũng chỉ đoán được tới một giới hạn. Sai số đoán ngày mai, 40 ván dev, thấp hơn là tốt:

| Bài | Giới hạn, giấu nhãn | Mạng không nhãn (2 seed) | Giới hạn, có nhãn |
|---|---:|---:|---:|
| AIM B | 0,0225 | 0,0230 / 0,0230 | 0,0169 |
| RPP K=20 | 2,06 (xấp xỉ) | 2,015 / 2,010 | 1,836 |
| Điều trị K=72 | 0,4339 | 0,4382 / 0,4398 | 0,4251 |
| Phân phối K=40 | 1,4851 | 1,613 / 1,588 | 1,4443 |

AIM B và RPP: mạng 4000 ván; hai bài kia: 1000 ván, 8 vòng. Trên AIM B, tỉ lệ cố định theo số hàng xóm đã nhận (không nhớ gì) là 0,0269.
Giới hạn giấu nhãn tính bằng cách cộng qua mọi bộ 4 luật và mọi cách xếp nhóm. Ở RPP công thức dùng phân phối chuẩn xấp xỉ, nên mạng có thể thấp hơn một chút.
Vậy trên AIM B và RPP mạng đã sát trần; muốn đoán tốt hơn phải có thêm thông tin về nhóm, không phải thêm dữ liệu hay mạng lớn hơn.

## 0d. WS-Option và Recurrent WS-Option trên bốn bài

3 seed, cùng 200 ván test chính thức. Trung bình (chênh lệch so với heuristic chia đều, khoảng tin cậy 95%):

| Bài | Heuristic | WS-Option | Recurrent WS |
|---|---:|---:|---:|
| RPP K=20 | 18,7 | 18,1 (−0,5 [−0,7; −0,3]) | 18,1 (−0,6 [−0,7; −0,4]) |
| RPP K=40 | 27,7 | 26,0 (−1,7 [−2,0; −1,4]) | 25,7 (−2,0 [−2,5; −1,4]) |
| Phân phối K=40 | 123,9 | 116,8 (−7,1 [−16,0; 0,3]) | 123,2 (−0,7 [−7,0; 7,0]) |
| Phân phối K=80 | 274,1 | 259,9 (−14,2 [−39,4; 11,3]) | 253,8 (−20,3 [−35,4; −3,6]) |
| Điều trị K=36 | −102,0 | −111,8 (−9,8 [−11,5; −8,0]) | −111,5 (−9,5 [−11,2; −7,7]) |
| Điều trị K=72 | −66,5 | −79,2 (−12,8 [−18,6; −4,0]) | −78,4 (−11,9 [−19,0; −5,8]) |

Trên ba bài này WS học từ 1000 ván thật.

AIM (600 ván thật, 3 seed, 200 ván test). Heuristic là quy tắc có sẵn tốt nhất của từng cấu hình: `normal-degree` ở A, `normal-score` ở B–F.

| Cấu hình (T, K) | Heuristic | WS-Option | Recurrent WS |
|---|---:|---:|---:|
| A (20, 10) | 45,0 | 31,3 (−13,7 [−24,8; −1,4]) | 37,2 (−7,7 [−19,5; 5,3]) |
| B (20, 25) | 165,9 | 113,8 (−52,1 [−64,7; −40,1]) | 114,6 (−51,4 [−70,3; −36,2]) |
| C (20, 50) | 319,1 | 279,4 (−39,7 [−64,0; −19,0]) | 281,0 (−38,1 [−47,8; −29,1]) |
| D (20, 75) | 402,6 | 405,8 (+3,2 [−10,4; 13,6]) | 402,9 (+0,4 [−8,1; 7,4]) |
| E (10, 50) | 221,3 | 190,8 (−30,5 [−46,7; −18,0]) | 187,1 (−34,3 [−42,7; −25,9]) |
| F (40, 50) | 402,7 | 375,4 (−27,2 [−36,1; −17,7]) | 368,7 (−33,9 [−57,3; −15,0]) |

WS không mua báo cáo. WS được cho biết nhãn nhóm.

## 1. Ý tưởng

Mỗi ngày có ba cách dùng cùng một ngân sách: can thiệp ngay, trả tiền để biết thêm, hoặc giữ lại cho ngày sau.
Phương pháp chấm cả ba bằng cùng một đơn vị (reward cuối ván), rồi để solver chọn cặp `(A, M)` khả thi có tổng cao nhất.

```
điểm(A, M) = lợi ích của A nếu sau đó không tiêu thêm đồng nào      ΔF
           + giá trị của số tiền còn lại                             G
           + phần tăng thêm nhờ được xem báo cáo từ M                D
```

## 2. Công thức

Gọi `h` là lịch sử công khai, `k` là tiền đang có, `b = k − c(A) − λ|M|` là tiền còn lại sau quyết định, `h'` là lịch sử ngày mai.

**Giá trị thụ động.** `Q0(h, A)` là tổng reward kỳ vọng từ hôm nay nếu làm `A` rồi **không tiêu gì nữa** đến hết ván.
`V0(h) = Q0(h, ∅)`. Lợi ích của `A` là

```
ΔF(h, A) = Q0(h, A) − V0(h)
```

**Giá trị của tiền.** Gọi `V(h, k)` là giá trị tối ưu khi có `k` tiền. Đặt

```
W(h, k) = V(h, k) − V0(h)
```

tức là có `k` tiền thì hơn không có đồng nào bao nhiêu. `W(h, 0) = 0`, và `W ≥ 0` vì luôn được phép không tiêu.

**Mệnh đề.** Với `h'(M)` là lịch sử ngày mai khi được xem báo cáo từ `M`, và `h'(∅)` khi không có báo cáo,

```
W(h, k) = max   { ΔF(h, A) + G(h, A, b) + D(h, A, M, b) }
         (A, M)

G(h, A, b)    = E[ W(h'(∅), b) ]
D(h, A, M, b) = E[ W(h'(M), b) ] − E[ W(h'(∅), b) ]
```

*Chứng minh.* Phương trình Bellman cho giá trị của `(A, M)` là `E[r + V(h', b)] = E[r + V0(h')] + E[W(h', b)]`.
Nếu không tiêu thêm thì `V0(h')` chính là phần còn lại của `Q0(h, A)`, nên theo tính chất kỳ vọng lặp `E[r + V0(h')] = Q0(h, A)`.
Đẳng thức này đúng dù `h'` có thêm báo cáo hay không, vì báo cáo không đổi vật lý và reward. Trừ `V0(h)` ở hai vế và tách `h'(M)` so với `h'(∅)`. ∎

*Kiểm tra số.* Vét cạn mọi hành động và mọi kết quả trên 6 ván AIM tí hon (4 người, 3 ngày, 2 suất, 3 luật có thể): hai vế bằng nhau ở cả 6 ván (sai số dưới 1e-9), và `G ≥ 0`, `D ≥ 0` ở mọi cặp `(A, M)`.
Phép này chỉ kiểm tra công thức. Nó không cho biết mạng có học được `G` hay không.

**Vì sao tách như vậy:**

- **Không tính trùng.** `ΔF` không chứa gì từ tiền còn lại. Mọi lợi ích của tiền nằm trong `G`.
- **Ít nhiễu hơn.** `G` và `D` không cần học từ tổng điểm cả ván. Phần may rủi chung của ván nằm trong `V0(h')` và đã bị trừ đi.
- **Giữ tiền có giá trị vì hai lý do**, cả hai nằm trong `G`: ngày mai còn được can thiệp, và lúc đó đã thấy phản hồi miễn phí.
- `D = 0` khi `M = ∅` hoặc `b` không đủ cho một can thiệp nào. Ở ngày cuối `G = D = 0`.

## 3. Ba phần được học thế nào

### 3.1. Hành động: `F(v | h, A)`

Reward tách theo đối tượng, nên học ở mức từng đối tượng:

```
Q0(h, A) = Σ_v F(v | h, A) − κ(A, d)
```

`F(v | h, A)` là tổng kết quả của riêng `v` từ hôm nay đến hết ván nếu không tiêu thêm.
Một mạng dùng chung cho mọi đối tượng, đầu vào chỉ gồm thông tin công khai:

| Loại đặc trưng | Ví dụ ở AIM |
|---|---|
| Tác động của `A` lên `v` | Số bạn đã kích hoạt ngay sau khi gieo |
| Lịch sử riêng của `v` | Đã bao nhiêu ngày có đủ 2, 3, 4 bạn mà chưa theo |
| Phản ứng của nhóm | Tỷ lệ theo và số lượt quan sát tại từng mức số bạn |
| Báo cáo đã mua | Tỷ lệ báo "đã đủ ngưỡng" của nhóm |
| Lân cận | Số bạn đang gần ngưỡng, phản ứng của nhóm các bạn đó |
| Thời gian | Số ngày còn lại |

**Nền heuristic.** `F = a · (điểm heuristic của v) + mạng(x_v)`. Lớp cuối của mạng khởi tạo bằng 0, `a` khớp bằng bình phương tối thiểu.
Mạng chỉ phải học phần heuristic nói sai. Trước lần học đầu tiên policy là đúng heuristic.

**Nhãn.**

- Từ ngày tiêu tiền cuối cùng trở đi: kết quả thật của `v` đến hết ván. Đây là nhãn Monte Carlo, đúng định nghĩa.
- Các ngày trước đó: `ρ_v hôm nay + F(v | h', ∅)`. Đây là nhãn bootstrap, vì sau đó ván có tiêu thêm.
- Khi train, tổng tiền được tiêu trong ván là ngẫu nhiên, có ván bỏ phí phần còn lại. Nhờ vậy có nhãn Monte Carlo ở mọi mức tiêu.

### 3.2. Tiền để dành: `G(h, A, b)`

Từ một bước chuyển thật `h → h'`, tính được nhãn cho **mọi** mức `b`, không cần chơi thêm:

```
nhãn G(h, A, b) = Ŵ(h'(∅), b) = max { ΔF̂(h', A') + Ĝ(h', A', b') + D̂(h', A', M', b') }
                                (A', M'), tổng chi ≤ b
```

Phép `max` do solver và các mạng hiện có tính. Env không được gọi lại và không bị sao chép.

- **Đầu vào:** `b`, số ngày còn lại, phản ứng từng nhóm và độ chắc chắn, số người còn có thể tác động, tóm tắt trạng thái sau `A`.
- **Ràng buộc:** `G(b = 0) = 0` và `G` không giảm theo `b`. Không ép lợi ích biên giảm dần, vì khi có ngưỡng hai suất có thể đáng hơn gấp đôi một suất.
- **Tiền lẻ:** `b` được làm tròn xuống mức can thiệp mua được, vì tiền thừa vô giá trị.
- **Thứ tự học:** lặp vài vòng, bắt đầu từ `G = 0`. Sau vòng `i`, `G` nhìn trước được `i` lần tiêu tiền.

### 3.3. Thông tin: `D(h, A, M, b)`

`D = Σ d(v)` trên các đối tượng được `M` phủ, mỗi đối tượng tính một lần. Nhãn của một lần mua thật:

```
nhãn D = điểm kế hoạch tốt nhất khi có báo cáo
       − điểm kế hoạch sẽ chọn nếu không có báo cáo
```

Cả hai đều được chấm bằng mạng **đã thấy** báo cáo, cùng mức tiền `b`. Nhãn này không âm và có cùng kỳ vọng với định nghĩa ở mục 2 khi mạng chấm đúng.
Báo cáo không làm đổi kế hoạch thì nhãn bằng 0.

**Giới hạn:** tổng `d(v)` không biểu diễn được trường hợp hai báo cáo chỉ có ích khi đi cùng nhau.
Ví dụ: một báo cáo nhiễu chưa đủ để đổi kế hoạch, nhưng hai báo cáo cùng chiều thì đủ. Bản đầu chấp nhận giới hạn này.

### 3.4. Chống lạc quan quá mức

Lấy `max` trên điểm dự đoán sẽ chọn trúng chỗ mạng đoán lố. Cách xử lý:

- Hai bộ mạng học trên hai nửa số ván. Bộ này chọn phương án, bộ kia chấm, để tạo nhãn `G` và `D`.
- Sau mỗi vòng, so tổng điểm dự đoán với reward thật của ván, theo từng mức tiền để dành. Nếu lệch có hệ thống thì hiệu chỉnh `G` bằng một hệ số.

## 4. Chọn hành động mỗi ngày

```
1. Đọc h, k. Với mỗi mức tiêu m = 0, 1, …, k (lưới thưa khi k lớn):
2.    Tạo các tập A có chi phí m:
        - theo heuristic
        - tham lam theo F
        - tham lam theo tỷ lệ phản ứng quan sát được của từng nhóm
3.    Với mỗi A, thêm dần điểm theo dõi theo độ phủ giá trị d, đến khi hết tiền cho phép.
4. Chấm mọi cặp bằng ΔF + G + D. Chốt cặp cao nhất trước khi thấy kết quả.
5. Nhận reward, Y, Z. Hôm sau làm lại từ đầu.
```

Mức `m = 0` là chờ. Không có luật nào bắt phải tiêu, phải đo, hay phải giữ tiền.

**Solver theo env.** Chỉ bước 2 thay đổi:

| Env | Tạo `A` |
|---|---|
| AIM | Tham lam trên đồ thị, vì lợi ích của một người phụ thuộc các người đã chọn |
| Điều trị | Lấy các làng điểm cao nhất |
| Phân phối hàng | Chọn khu, cửa hàng, số thùng, có phí khu dùng chung |
| RPP | Chèn điểm vào tuyến, rồi cải thiện thứ tự |

Có thể thay bước 2–4 bằng một MILP chọn `A`, `M` và tiền để dành cùng lúc. Chưa có bằng chứng cách đó tốt hơn trên AIM, nên không đưa vào bản đầu.

## 5. Train

```
Đầu vào: N ván (mặc định 1000), mỗi ván là một quỹ đạo thật, không chơi lại.

Giai đoạn 1 (40%):  A theo heuristic và ngẫu nhiên. Tổng tiền tiêu và cách chia theo ngày ngẫu nhiên.
                    Một phần ván có mua báo cáo.
                    → học F, rồi lặp G, rồi học D.
Giai đoạn 2 (30%):  chơi theo Q hiện tại, có nhiễu ở A và ở mức tiêu mỗi ngày.
                    → học lại cả ba trên toàn bộ dữ liệu.
Giai đoạn 3 (30%):  chơi theo Q, nhiễu nhỏ hơn. → học lại lần cuối và kiểm tra hiệu chỉnh.
```

Agent không nhận luật ẩn, họ luật, trạng thái ẩn hay seed. Mọi chỉnh sửa chỉ dựa trên instance phát triển.

## 6. Có phải RL không?

Có. Đây là **value-based RL** trên lịch sử công khai:

- `W` thỏa một phương trình Bellman (mục 2), `G` được học bằng fitted Q-iteration trên phương trình đó.
- `F` là đánh giá policy "không tiêu nữa", học bằng Monte Carlo và bootstrap.
- Policy là `argmax` của Q, được cải thiện qua các vòng tự chơi có thăm dò.

## 7. Quan hệ với các hướng khác

| | Giống | Khác |
|---|---|---|
| INTACT | Chọn cả cặp `(A, M)`, tách giá trị cơ sở và giá trị báo cáo | Không có intent và decoder. Học theo từng đối tượng, không học từ tổng điểm cả ván |
| [SEQUOIA](https://arxiv.org/abs/2503.01919) | Học giá trị, solver tìm hành động tổ hợp | Có luật ẩn, mua thông tin, và ngân sách dùng chung cho cả ván |
| [LSFlow](https://arxiv.org/abs/2601.22211), [SRL](https://arxiv.org/abs/2505.19053) | Solver bảo đảm hành động hợp lệ | Không có mạng policy riêng |
| World model | | Không học mô hình chuyển trạng thái và không mô phỏng |

Ý "hôm nay ưu tiên lợi ích hay thông tin" của intent giờ là kết quả của việc so `ΔF`, `G` và `D`, không phải một module.
Nếu `G` học không ổn định, world model là phương án dự phòng: học xác suất đổi trạng thái mỗi ngày rồi mô phỏng để ước lượng `W`.

## 8. Kiểm chứng

**Đối chứng**, dùng cùng dữ liệu train nếu có thể:

| Bản | Trả lời câu hỏi |
|---|---|
| Lịch chia tiền cố định (bản hiện tại) | Tự quyết mức tiêu mỗi ngày có hơn không? |
| Tiêu hết ngày đầu | Để dành tiền đáng bao nhiêu? |
| Không mua, mua một nửa, mua nhưng bị giấu | Báo cáo có đáng tiền không? |
| Chọn `A` trước rồi mới chọn `M` | Chọn cùng lúc có ích không? |
| Che phản ứng của nhóm | Học luật ẩn đáng bao nhiêu? |
| Heuristic, WS-Option, Bayes | Mốc ngoài |

**Tiêu chí đặt trước:**

- **Tiêu chí chính (người dùng đổi ngày 24/12/2026, sau khi xem kết quả dev, trước khi chạy test):** bản RL phải hơn các heuristic có sẵn của từng env, với khoảng tin cậy 95% không chứa 0.
  Trên AIM là 6 heuristic trong `IM/Agent.py`: `normal`, `average`, `static` ghép với `score`, `degree`. `normal-score` là đối thủ mạnh nhất đã biết (dồn hết ngày đầu).
- Lịch cố định là đối chứng tự thiết kế sau khi đã biết đặc tính env, không phải baseline phải thắng. Vẫn báo số của nó.
  Tiêu chí cũ đòi bản RL phải hơn lịch cố định; theo tiêu chí đó thì bản RL trượt ở dev (mục 9).
- Trên AIM, tỷ lệ mua phải gần 0 khi báo cáo không đáng tiền. Trên env điều trị giá 0,1, bản có mua phải hơn bản không mua.
- Không chỉnh env sau khi xem kết quả của phương pháp.

## 9. Đã có gì, còn thiếu gì

| Phần | AIM (`JointEnvs/aim_learn.py`) | Điều trị (`JointEnvs/residual.py`) |
|---|---|---|
| Nền heuristic + học theo từng đối tượng | Có. Nhãn hiện dùng một giá `c` cho mỗi lần can thiệp sau, chưa phải `F` thụ động | Có, nhãn 5 ngày cộng giá `c` |
| `D` bằng tổng `d(v)` | Có | Có |
| `G` học được | Có, ở `JointEnvs/aim_reserve.py`. Đây là bản chính. Lịch cố định trong `aim_learn.py` là đối chứng | **Chưa.** Đang giả định chi đều |
| Hai bộ mạng, hiệu chỉnh | Bản sửa dùng hai mạng lấy trung bình, và chỉnh `G` theo điểm thật | **Chưa** |

**Kết quả thử `G` trên AIM.** Ván dev, cấu hình B, C, E, 2 seed train, 60 ván mỗi cấu hình, 1000 ván train mỗi bản.
Số node kích hoạt trung bình. Hai bản `G` được chỉnh trên chính các ván này, nên đây không phải kết quả chính thức.

| Bản | Điểm | So với lịch cố định (95%) |
|---|---:|---:|
| Heuristic | 243,2 | −33,5 [−38,0; −28,9] |
| Lịch cố định (`aim_learn.py`) | **276,7** | 0 |
| `G` bằng fitted Q-iteration (commit e116ab9) | 245,5 | −31,2 [−47,2; −15,6] |
| `G` học từ kết quả thật | 266,5 | −10,2 [−19,1; −1,3] |
| Mạng chọn người của bản sửa, chạy theo lịch cố định | 269,2 | −7,5 [−12,4; −2,9] |

- `G` học từ kết quả thật hơn heuristic `normal-score` nhưng kém lịch cố định. Đây là bản RL chính, sẽ chạy test chính thức theo tiêu chí mới ở mục 8.
- Phần lớn khoảng cách còn lại đến từ mạng chọn người `F` thụ động, không phải từ cách chia tiền.
- Cho mỗi ván một cách chia riêng chưa thấy có lợi so với một lịch chung.
- Cả hai bản đều gần như không mua báo cáo.

**Rủi ro đã biết:**

- **Env điều trị.** Mốc "không tiêu nữa" rất xa cách chơi thật, vì ngày nào cũng cần điều trị. Công thức vẫn đúng, nhưng `G` sẽ phải gánh phần lớn giá trị và khó học.
  Có thể phải đổi mốc thành "tiếp tục theo heuristic". Khi đó `V0`, `ΔF` và nhãn đều phải định nghĩa lại theo mốc mới, và lợi ích của `A` không còn tách khỏi tiền còn lại.
- **Sai số cộng dồn.** `G` học từ `F` và chính nó, nên sai ở `F` sẽ truyền sang quyết định giữ tiền.
- **RPP.** Env chưa trả lợi nhuận từng điểm đã ghé. Phải bổ sung trước khi dùng `F`.
