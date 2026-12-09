# Tổng Hợp Kiến Thức Chi Tiết Về Bài Toán Credit Scoring & Risk Modeling Trong Ngân Hàng / Fintech

---

## 1. Bản Chất Dữ Liệu Tài Chính & Phân Phối Dữ Liệu Trong Credit Scoring

### 1.1. Đặc thù phân phối dữ liệu tài chính

Dữ liệu tài chính hiếm khi tuân theo phân phối chuẩn (Normal Distribution) mà thường phản ánh các quy luật hành vi và cơ chế thị trường (nguyên lý Pareto 80/20, giới hạn tự nhiên không âm, tác động tích lũy của lãi kép, tương tác nhân, yếu tố mùa vụ/lương thưởng):

* **Phân phối chuẩn (Normal Distribution):** Hình chuông đối xứng (`mean = median = mode`). Điểm tín dụng cá nhân thường tiệm cận chuẩn; tận dụng Định lý giới hạn trung tâm (CLT) để chuẩn hóa các chỉ số tổng hợp.
* **Phân phối lệch (Skewed Distribution):**
  * *Lệch phải (Right-skewed):* Đuôi kéo dài bên phải, đa số giá trị thấp nhưng có một vài giá trị cực cao (ví dụ: số dư tài khoản, thu nhập).
  * *Lệch trái (Left-skewed):* Ít gặp hơn, xuất hiện ở chỉ số chi phí hoặc khấu hao.
* **Phân phối đuôi dày (Heavy-tailed):** Độ nhọn (Kurtosis) cao, xác suất xuất hiện giá trị cực đoan lớn (ví dụ: giá trị giao dịch ATM, dư nợ lớn).
* **Zero-inflated data:** Dữ liệu chứa lượng giá trị `0` vượt mức kỳ vọng (ví dụ: 70% khách hàng không phát sinh giao dịch dịch vụ cao cấp trong tháng). Xử lý bằng mô hình *Zero-inflated Poisson* hoặc *Negative Binomial*.
* **Tính chu kỳ (Seasonal patterns):** Biến thiên theo cuối tháng, cuối tuần, dịp lễ Tết, mùa tựu trường → cần tách thành phần chu kỳ ra khỏi xu hướng (*Time-series decomposition*).
* **Dữ liệu đa đỉnh (Bimodal / Mixing Distributions):** Do gộp chung nhiều phân khúc khác nhau (thành thị – nông thôn, cá nhân – doanh nghiệp, VIP – đại trà) làm một tập duy nhất → cần phân tầng (*stratification*) hoặc phân nhóm khách hàng trước khi modeling.

### 1.2. Mối quan hệ giữa loại dữ liệu và dạng phân phối

| Loại dữ liệu | Đặc tính | Phân phối phù hợp | Ví dụ trong Banking/Credit |
| :--- | :--- | :--- | :--- |
| **Dữ liệu đếm (Count)** | Rời rạc, không âm, lệch phải | Poisson, Negative Binomial, Zero-inflated | Số lần giao dịch/tháng, số lần trễ hạn |
| **Dữ liệu giá trị (Amount)** | Liên tục, có giới hạn dưới, đuôi dày | Log-normal, Gamma, Exponential | Giá trị giao dịch, dư nợ, chi tiêu thẻ |
| **Tỷ lệ/Phần trăm (Ratio)** | Giới hạn trong khoảng `[0, 1]` | Beta, Normal giới hạn | Tỷ lệ nợ xấu, tỷ lệ sử dụng hạn mức (Utilization) |
| **Thời gian (Duration)** | Luôn dương, lệch phải | Exponential, Weibull | Thời gian giữa các giao dịch, vòng đời khách hàng, time-to-default |

### 1.3. Đo lường & Ứng dụng xử lý phân phối trong Credit Scoring

* **Chỉ số đo lường:** Dùng **Skewness** (độ lệch) và **Kurtosis** (độ nhọn). Khi dữ liệu bị lệch, sử dụng **Median, P25, P75** thay vì Mean và Standard Deviation (SD).
* **Hệ quả nếu giả định sai phân phối:** Giả định dư nợ tuân theo phân phối chuẩn thay vì heavy-tailed sẽ đánh giá thấp nghiêm trọng rủi ro nợ xấu lớn.
* **Xử lý trong pipeline Credit Scoring:**
  * Kiểm tra phân phối biến đầu vào; áp dụng **log-transform (`log(x+1)`)**, **Box-Cox**, hoặc **Winsorize / Clip theo percentile** (ví dụ 1%–99%) cho các biến lệch phải.
  * Sử dụng **Gamma GLM** cho biến chi tiêu/dư nợ lệch phải.
  * Áp dụng **Framework 4 bước:** (1) Xác định loại dữ liệu → (2) Kiểm tra ràng buộc tự nhiên (âm/dương, biên) → (3) Phân tích quy trình sinh dữ liệu → (4) Kiểm định và so sánh mô hình bằng **AIC/BIC** hoặc **Cross-Validation**.

---

## 2. Hai Cái Bẫy Phân Tích Dữ Liệu: Mixing Distributions & Simpson’s Paradox

* **Mixing Distributions:** Dữ liệu khách hàng là sự pha trộn của nhiều phân khúc có hành vi khác nhau. Khi gộp chung và nhìn vào chỉ số tổng hợp (mean, median tổng thể), bức tranh thực tế từng nhóm bị che khuất, dẫn đến cấp hạn mức sai hoặc đánh giá rủi ro tín dụng lệch.
* **Simpson’s Paradox:** Xu hướng trong từng phân khúc đều giống nhau, nhưng khi gộp lại toàn bộ tập dữ liệu thì xu hướng đó biến mất hoặc đảo ngược hoàn toàn do sự xuất hiện của **biến gây nhiễu (Confounder)** và sự chênh lệch kích thước mẫu giữa các nhóm.
  * *Ví dụ tín dụng:* Ở tổng thể tưởng rằng "số dư cao → ít vỡ nợ", nhưng thực tế quy luật này chỉ đúng ở nhóm thu nhập thấp, còn ở nhóm thu nhập cao mối quan hệ này gần như không tồn tại. Hoặc tỷ lệ tất toán sớm ở tổng thể thấp nhưng lại cực cao ở một phân khúc nhỏ, gây rủi ro thanh khoản.
* **Phương pháp phòng tránh:**
  1. **Phân tích đa cấp độ (Multi-level Analysis):** Luôn đối chiếu kết quả ở cả cấp tổng thể và cấp phân khúc.
  2. **Xác định và kiểm soát biến gây nhiễu (Confounders):** Dùng phân tầng (*stratification*) hoặc đưa biến kiểm soát (khu vực, kênh bán, thu nhập, loại khách hàng) vào mô hình hồi quy.
  3. **Báo cáo kích thước mẫu & cấu trúc dữ liệu:** Ghi rõ số lượng quan sát từng nhóm để tránh ngộ nhận khi mẫu mất cân đối.
  4. **Weighted & Stratified Analysis:** Đánh trọng số hoặc lấy mẫu phân tầng khi một phân khúc lớn áp đảo.
  5. **Trực quan hóa theo từng phân khúc & Robustness Check:** Kiểm tra tính nhất quán của kết quả qua các quý/năm hoặc khi loại bỏ từng phân khúc.

---

## 3. Chuyển Hóa Business Question Thành Target Variable & Các Loại Bias

### 3.1. Quy trình 4 bước định nghĩa Target Variable

Thất bại trong các dự án Data Science ngân hàng thường bắt nguồn từ việc định nghĩa sai biến mục tiêu (Target Variable):

1. **Hiểu rõ quyết định business cần hỗ trợ:** Mô hình phục vụ khâu nào trong quy trình (phê duyệt tín dụng, phân bổ hạn mức, thu hồi nợ sớm, marketing)?
2. **Chuyển quyết định thành sự kiện quan sát được:** Chuyển khái niệm nghiệp vụ ("khách hàng tốt/xấu") thành sự kiện đo lường được trong dữ liệu lịch sử (ví dụ: không quá hạn trong một khoảng thời gian).
3. **Gắn target variable với mốc thời gian cụ thể:** Xác định rõ **Observation Window** (cửa sổ quan sát để tạo feature trước/tại thời điểm quyết định), **Performance Window** (cửa sổ theo dõi hành vi trả nợ sau giải ngân, ví dụ 3 tháng hoặc 12 tháng), và **Label Maturity** (độ chín của nhãn).
4. **Đảm bảo phản ánh đúng mục tiêu kinh doanh:** Ví dụ, dùng `DPD 30+` (quá hạn trên 30 ngày) có thể dễ tạo nhãn nhưng nếu ngân hàng quan tâm đến tổn thất tín dụng thực tế và khả năng thu hồi nợ thì cần định nghĩa chuẩn xác hơn (ví dụ `DPD 90+` trong 12 tháng).

* *Lưu ý kiểm tra target:* Phân tích phân phối target, tỷ lệ Positive/Negative (Bad Rate), và độ ổn định của label qua các thời kỳ (cohort).

### 3.2. Selection Bias & Reject Inference

* **Bản chất Selection Bias:** Trong bài toán phê duyệt tín dụng (Application Scoring), ngân hàng nhận 100.000 hồ sơ nhưng chỉ duyệt và giải ngân 40.000 hồ sơ; 60.000 hồ sơ bị từ chối (reject) không có nhãn trả nợ thực tế. Mô hình chỉ được train trên 40.000 hồ sơ đã qua sàng lọc bởi policy cũ sẽ kế thừa điểm mù của chính sách đó.
* **Lưu ý:** *Random Train/Test Split không giải quyết được Selection Bias* vì cả hai tập đều lấy từ cùng một phân phối đã bị sàng lọc.
* **Reject Inference (Suy luận hồ sơ bị từ chối):** Các kỹ thuật khai thác dữ liệu nhóm bị từ chối gồm:
  * **Reweighting / Augmentation:** Điều chỉnh trọng số cho các mẫu có nhãn để bù đắp cơ chế chọn mẫu.
  * **Parceling:** Phân nhóm các hồ sơ bị từ chối theo điểm dự báo và gán nhãn giả định (Good/Bad) theo tỷ lệ ước lượng.
  * **Reclassification / Semi-supervised Learning / Generative Models:** Kết hợp dữ liệu có nhãn và không nhãn.
  * *Cảnh báo thực nghiệm (Ehrhardt et al., 2021):* Không có phương pháp Reject Inference nào luôn vượt trội trong mọi điều kiện; việc gán nhãn giả định sai có thể làm mô hình kém hơn mô hình chỉ train trên tập đã duyệt do thiếu Ground Truth kiểm chứng.

### 3.3. Delayed Label & Point-in-Time Correctness

* **Delayed Label:** Nếu đưa các khoản vay mới giải ngân chưa đủ *Performance Window* (chưa đạt *Label Maturity*) vào tập huấn luyện và mặc định gán nhãn là `Good`, mô hình sẽ học sai lệch nghiêm trọng.
* **Giải pháp:** Bắt buộc dùng **Out-of-Time Validation (OOT)** trên các cohort phát sinh sau giai đoạn train và đã đủ độ chín nhãn. Đảm bảo **Point-in-Time Correctness** (tại thời điểm ra quyết định chỉ dùng dữ liệu thực sự tồn tại ở thời điểm đó).

---

## 4. Data Leakage vs. Overfitting Trong Credit Scoring

| Tiêu chí so sánh | Overfitting (Quá khớp) | Data Leakage (Rò rỉ dữ liệu) |
| :--- | :--- | :--- |
| **Bản chất** | Vấn đề của **mô hình** (học thuộc lòng nhiễu và pattern cục bộ trong tập train). | Vấn đề của **dữ liệu / pipeline** (chứa thông tin từ tương lai hoặc biến liên quan trực tiếp đến target mà tại thời điểm dự đoán không thể biết). |
| **Nguyên nhân** | Mô hình quá phức tạp (nhiều cây, nhiều tham số), quá nhiều feature nhiễu, dataset nhỏ. | Đưa biến tương lai vào (ví dụ: "trạng thái khoản vay hiện tại đã trễ hạn", "kết quả điều tra gian lận"), hoặc lỗi chuẩn hóa/xử lý dữ liệu trước khi chia train/test. |
| **Biểu hiện** | Hiệu năng trên **Train rất cao**, nhưng trên **Validation/Test giảm rõ rệt**. | Hiệu năng trên **cả Train và Test đều cao bất thường** (ví dụ AUC = 0.97), nhưng **sụp đổ hoàn toàn khi lên Production**. |
| **Cách xử lý** | Giảm độ phức tạp mô hình, Regularization, tuning hyperparameter, giảm feature thừa, tăng dữ liệu. | Không thể chữa bằng tuning/regularization. Phải rà soát toàn bộ pipeline, xác định chặt mốc `prediction time`, loại bỏ biến vi phạm Point-in-Time. |

---

## 5. Vòng Đời Mô Hình & Quản Trị Rủi Ro Mô Hình (Model Lifecycle & Governance)

Theo chuẩn quản trị rủi ro ngân hàng (Basel II/III, IFRS9, quy định NHNN), mỗi mô hình Credit Scoring là một tài sản rủi ro và phải đi qua **6 giai đoạn chuẩn hóa**:

1. **Giai đoạn 1 – Model Development (Data Scientist / Model Developer):**
   * Xác định problem statement, xây dựng data lineage, feature engineering, modeling, testing, benchmarking.
   * Đầu ra bắt buộc: **Model Development Document (MDD)**, Model Prototype, Dataset & Code được quản lý version.
2. **Giai đoạn 2 – Independent Validation (Model Risk / Independent Validator):**
   * Kiểm định độc lập: tái chạy (replicate) code & kết quả, so sánh benchmark, thực hiện Backtesting, Out-of-Time (OOT) validation, Stress Test, kiểm tra bias/fairness và explainability.
   * Đầu ra: **Validation Report** với kết luận (*Pass / Conditional Pass / Reject*) và danh sách *Findings/Issues*.
3. **Giai đoạn 3 – Governance & Approval (Model Governance / Model Risk Committee):**
   * Xem xét MDD và Validation Report, phân loại mức độ trọng yếu rủi ro (*Materiality*), chỉ định Model Owner / Monitoring Owner, ghi nhận vào **Model Inventory**.
   * Đầu ra: **Approval Memo** chính thức trước khi Go-live.
4. **Giai đoạn 4 – Implementation & Deployment (IT / Model Ops):**
   * Chuyển đổi code sang môi trường vận hành (SQL, API, PMML, SAS), kiểm định song song UAT và PROD đảm bảo khớp kết quả 100%, thiết lập control checks cho real-time/batch scoring.
   * Đầu ra: **Implementation Note / Sign-off**, Baseline performance.
5. **Giai đoạn 5 – Ongoing Monitoring (Model Owner / Risk Monitoring Team):**
   * Theo dõi định kỳ (hàng tháng/hàng quý) các chỉ số: **AUC, KS, Gini, PSI, CSI, Calibration (O/E Ratio), Bad Rate theo decile/segment**.
   * Đầu ra: **Monitoring Report**, cảnh báo drift/degradation.
6. **Giai đoạn 6 – Recalibration / Redevelopment / Retirement:**
   * *Recalibration:* Hiệu chỉnh lại tham số/điểm số khi drift ở mức trung bình hoặc lệch calibration.
   * *Redevelopment:* Xây dựng lại mô hình mới (Challenger thay thế Champion) khi khả năng phân biệt suy giảm mạnh hoặc nghiệp vụ thay đổi.
   * *Retirement:* Ngừng sử dụng mô hình và cập nhật trạng thái trong Model Inventory.

---

## 6. Model Development Document (MDD) — "Hộ Chiếu" Triển Khai Mô Hình

Mô hình không có MDD đạt chuẩn sẽ bị Validation/Audit từ chối triển khai bất kể AUC cao đến đâu.

### 6.1. Cấu trúc 10 phần bắt buộc của một MDD chuẩn ngân hàng

1. **Executive Summary:** Tóm tắt mục tiêu, phạm vi, loại mô hình, kết quả chính.
2. **Business Context & Objectives:** Bài toán nghiệp vụ, KPI, phạm vi áp dụng (sản phẩm, phân khúc).
3. **Data Description & Preparation:** Nguồn dữ liệu (LOS, Core Banking, CIC...), **Data Lineage** (sơ đồ truy vết từ raw data đến modeling table), quy tắc làm sạch dữ liệu.
4. **Feature Engineering:** Quy trình tạo biến, chọn biến, chỉ số **IV (Information Value)**, **WOE (Weight of Evidence)**, quy tắc xử lý missing/outlier, lý do giữ/loại từng biến kèm con số cụ thể.
5. **Model Methodology:** Thuật toán lựa chọn (ví dụ Logistic Regression, LightGBM), phương pháp chia train/test/OOT, kiểm định thống kê.
6. **Model Performance & Benchmarking:** AUC, KS, Gini, Lift chart, bảng phân tích theo Decile, so sánh với mô hình hiện hữu hoặc Rule-based baseline.
7. **Stability & Robustness:** Kiểm định PSI, CSI, Performance drift qua các cohort, **Stress Test**.
8. **Limitations & Assumptions:** Các giả định mô hình (ví dụ: thu nhập khai báo phản ánh thực tế) và giới hạn áp dụng (ví dụ: không áp dụng cho khách hàng tự kinh doanh, độ trễ cập nhật dữ liệu CIC).
9. **Implementation & Monitoring Plan:** Kế hoạch tích hợp hệ thống, UAT, tần suất giám sát (hàng tháng/quý), chỉ số theo dõi, **ngưỡng cảnh báo (vàng/đỏ)** và quy trình xử lý khi vượt ngưỡng.
10. **Appendices:** Danh mục toàn bộ biến, thống kê mô tả, trọng số/hệ số mô hình, biểu đồ ROC, Lift, Decile.

### 6.2. 7 Lỗi phổ biến khiến MDD bị Validation trả về

1. **Chỉ ghi kết quả mà không giải thích quy trình/rationale:** Ví dụ ghi *"Loại biến age_group vì IV thấp"* thay vì ghi rõ *"age_group (IV = 0.012 < 0.02), không phân tách rủi ro theo decile → loại"*.
2. **Thiếu Data Lineage:** Không mô tả rõ luồng ghép nối dữ liệu (ví dụ: `LOS → merge CIC → combine Core Banking → feature engineering → modeling table`) khiến Validator không thể replicate.
3. **Thiếu Assumptions & Limitations:** Bị Audit đánh dấu là *Model Risk Issue*.
4. **Feature Engineering thiếu minh bạch:** Ghi chung chung *"Xử lý missing cho income"* thay vì *"income_missing < 8% → thay bằng median theo nhóm nghề nghiệp"*; hoặc ghi *"Loại biến vì correlation cao"* thay vì *"loan_amount corr = 0.87 với total_obligation → loại để tránh multicollinearity"*.
5. **Không có Benchmarking:** Thiếu bảng chứng minh mô hình mới vượt trội so với baseline (ví dụ: Rule-based KS = 0.25 vs. PD model KS = 0.44, tăng 76%).
6. **Thiếu kiểm định Stability & Drift:** Thiếu biểu đồ PSI, performance drift, và kết quả Stress test.
7. **Monitoring Plan quá chung chung:** Chỉ ghi *"Theo dõi hàng tháng"* thay vì quy định rõ KPI (`AUC ≥ 0.80, KS ≥ 0.35, PSI < 0.25`), ngưỡng cảnh báo (`PSI > 0.25` cảnh báo vàng; `AUC giảm > 0.05` cảnh báo đỏ) và luồng phê duyệt cập nhật.

---

## 7. Kiểm Định Thống Kê & Các Sai Lầm Thực Chiến Trong Tín Dụng

### 7.1. Nguyên tắc chọn kiểm định thống kê

Trả lời 3 câu hỏi cốt lõi: **(1) Đang so sánh loại dữ liệu gì?** (Tỷ lệ → Z-test/Chi-square; Trung bình → T-test/ANOVA; Thứ hạng → Mann-Whitney/Wilcoxon) — **(2) Bao nhiêu nhóm?** — **(3) Các nhóm độc lập hay bắt cặp (paired/trước-sau)?**

### 7.2. 7 Sai lầm thường gặp khi kiểm định trong Banking/Credit Scoring

1. **Thiết lập giả thuyết ($H_0/H_1$) tách rời mục tiêu kinh doanh:** Dùng kiểm định hai phía (*two-tailed*) khi doanh nghiệp chỉ cần kiểm chứng sự cải thiện một chiều (*one-tailed*).
2. **Nhầm lẫn Statistical Significance với Business/Economic Significance:** Với mẫu lớn (ví dụ 50.000 khách hàng/nhóm), chênh lệch cực nhỏ vẫn cho `p-value < 0.05` nhưng không đạt ngưỡng hiệu quả tài chính để hành động. Cần đánh giá kèm **Effect Size** và **ROI**.
3. **Hiểu sai định nghĩa P-value:** P-value là xác suất quan sát được dữ liệu hiện tại (hoặc cực đoan hơn) *nếu $H_0$ đúng*, **không phải** xác suất $H_0$ đúng.
4. **Bỏ qua phân tích chi phí của Type I Error và Type II Error:**
   * **Type I Error (False Positive):** Từ chối khách hàng tốt → mất doanh thu lãi vay.
   * **Type II Error (False Negative):** Phê duyệt khách hàng xấu → phát sinh nợ xấu (tổn thất vốn gốc lớn).
   * Ngân hàng thường chấp nhận tăng nhẹ Type I để giảm thiểu Type II, chọn ngưỡng $\alpha$ dựa trên khẩu vị rủi ro (Risk Appetite) thay vì mặc định `0.05`.
5. **Sampling Bias khi thu thập dữ liệu:** Khảo sát qua kênh app dẫn đến *self-selection bias*, *survivorship bias*, *channel bias*.
6. **Loại bỏ Outliers một cách máy móc:** Trong tín dụng/thẻ, outlier chi tiêu lớn có thể là khách hàng VIP hoặc thẻ doanh nghiệp (nhóm sinh lời cao) chứ không phải lỗi dữ liệu.
7. **Bỏ qua Seasonality & Trend khi so sánh giữa các thời kỳ:** So sánh Q1 (sau Tết, nhu cầu vay cao nhưng chất lượng tín dụng thấp hơn) với Q3 (mùa tựu trường, điểm tín dụng cao hơn) mà không dùng YoY hoặc biến kiểm soát thời gian sẽ dẫn đến kết luận sai.

### 7.3. Đánh giá tác động chính sách bằng Difference-in-Differences (DiD)

* Khi không thể chạy A/B test chuẩn, **DiD** bóc tách **tác động thuần** của chính sách khỏi xu hướng chung của thị trường bằng cách lấy chênh lệch thay đổi của nhóm *Treatment* trừ đi chênh lệch thay đổi của nhóm *Control* ($\text{DiD} = \Delta \text{Treatment} - \Delta \text{Control}$).
* Điều kiện tiên quyết: **Parallel Trends** (trước khi áp dụng chính sách, hai nhóm phải có xu hướng biến động song song). Có thể kết hợp Matching (theo tuổi, thu nhập, số dư) và Regression để kiểm soát tính đồng nhất và tránh hiệu ứng lan tỏa (*spillover effect*).

---

## 8. Validation, Calibration, Stress Testing & Backtesting

Một framework validation toàn diện ở môi trường production gồm 3 lớp: **Conceptual Soundness** (tính hợp lý về logic, dữ liệu, feature), **Outcome Analysis** (độ tin cậy dự báo trên từng phân khúc nhỏ và đo lường độ bất định *Prediction Uncertainty* qua Conformal Prediction, Calibration), và **Ongoing Monitoring**.

### 8.1. Calibration & Tối ưu ngưỡng phê duyệt (Cut-off Optimization)

* **Discrimination vs. Calibration:** Các chỉ số **AUC, Gini, KS** chỉ đo khả năng xếp hạng/phân biệt giữa Good và Bad, **không** đảm bảo xác suất vỡ nợ dự báo (PD) khớp với tỷ lệ vỡ nợ thực tế (Bad Rate).
* **Tác động đến Expected Loss ($\text{EL}$):**
  $$\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$$
  Nếu mô hình dự báo PD = 5% trong khi thực tế Bad Rate = 10% ($\text{O/E Ratio} = 2$), ngân hàng đang đánh giá thấp một nửa tổn thất dự kiến.
* **Công cụ đánh giá & hiệu chỉnh:** Dùng **Reliability Diagram**, **O/E Ratio** (Observed/Expected), **Brier Score**; hiệu chỉnh bằng **Platt Scaling** hoặc **Isotonic Regression**. Đảm bảo đồng nhất định nghĩa Default và kỳ hạn rủi ro (PD 3 tháng khác PD 12 tháng).
* **Cut-off Optimization:** Kết hợp điểm **A-Score** với **Knock-out Rules** và Decision Engine để tìm ngưỡng cắt tối ưu hóa lợi nhuận kỳ vọng và khẩu vị rủi ro (tỷ lệ duyệt cao nhất không đồng nghĩa lợi nhuận cao nhất do chi phí tổn thất của 1 khoản Bad thường gấp nhiều lần lợi nhuận của 1 khoản Good).

### 8.2. Stress Testing (Kiểm tra sức chịu đựng trước kịch bản bất lợi)

Thực hiện trong giai đoạn Validation trước khi Go-live nhằm đánh giá độ bền (*robustness*) và giới hạn chịu đựng của mô hình:

1. **Data Stress Test:** Mô phỏng biến động dữ liệu đầu vào (ví dụ: thu nhập giảm 10–20%, dư nợ tăng 20–30%, số lần trễ hạn tăng 1–2 lần) và đo mức suy giảm của AUC, KS, PSI, Bad Rate.
2. **Portfolio Stress Test:** Mô phỏng cú sốc vĩ mô lên toàn danh mục (GDP giảm, thất nghiệp và lãi suất tăng, bad rate thị trường tăng gấp đôi từ 3% → 6%) để đánh giá tác động lên phân phối điểm, tỷ lệ phê duyệt, Expected Loss và hạn mức vốn (IFRS9, ICAAP).
3. **Parameter Stress Test:** Retrain mô hình trên các mẫu con, random seed hoặc vùng địa lý khác nhau để kiểm tra tính ổn định của hệ số (*coefficient stability*).
4. **Reverse Stress Testing:** Đặt câu hỏi ngược: *"Thị trường phải xấu đến mức độ nào (bad rate hoặc thất nghiệp tăng bao nhiêu) thì chiến lược phê duyệt/mô hình bắt đầu sụp đổ hoặc vượt ngưỡng chịu đựng rủi ro?"*

* *Sai lầm cần tránh:* Chỉ stress từng biến đơn lẻ mà bỏ qua **correlated shocks** (thất nghiệp tăng, thu nhập giảm và trễ hạn tăng xảy ra đồng thời).

### 8.3. Backtesting & Monitoring sau Go-live

Thực hiện định kỳ sau khi vận hành (6–12 tháng) trên dữ liệu khách hàng thực tế phát sinh sau thời điểm Go-live và đã đủ *Label Maturity*:

* **5 nhóm chỉ tiêu Backtesting & Ngưỡng hành động:**
  1. **Discrimination (Khả năng phân biệt):** Theo dõi **AUC, KS, Gini**. Cảnh báo/Recalibrate nếu `AUC giảm > 0.05` hoặc `KS giảm > 0.05` so với baseline phát triển.
  2. **Calibration (Độ khớp xác suất):** So sánh PD dự báo vs. Bad Rate thực tế. Cần Recalibrate nếu tỷ lệ `Actual / Predicted > 1.25` hoặc `< 0.75` (lệch > 20%).
  3. **Stability (Độ ổn định phân phối):** Theo dõi **PSI (Population Stability Index)** và **CSI (Characteristic Stability Index)**:
     * `PSI < 0.10`: Ổn định.
     * `PSI 0.10 – 0.25`: Cảnh báo sớm (drift nhẹ).
     * `PSI > 0.25`: Drift mạnh.
  4. **Monotonicity / Trend Analysis theo Decile:** Bad rate thực tế phải tăng đơn điệu khi điểm tín dụng giảm dần qua từng decile.
  5. **Benchmark Comparison:** Đối chiếu hiệu quả thực tế với mô hình cũ hoặc rule-based.
* **Phân biệt hành động xử lý Drift:**
  * *Gini ổn định nhưng xác suất dự báo lệch Bad Rate thực tế* → **Recalibrate**.
  * *PSI tăng nhưng Gini và Calibration vẫn ổn định* → **Điều tra nguyên nhân phân khúc và tiếp tục giám sát** (không vội retrain).
  * *Gini suy giảm mạnh, mối quan hệ Feature–Target thay đổi (Concept Drift)* → **Retrain hoặc Rebuild** (Challenger vs. Champion).
  * *Biến đầu vào thay đổi do lỗi hệ thống / lệch logic tính feature giữa Training và Serving* → **Sửa Data Pipeline** trước khi can thiệp mô hình.

---

## 9. Bài Toán Mở Rộng Trong Quản Trị Tín Dụng & Khách Hàng Ngân Hàng

### 9.1. Mô hình dự đoán hạn mức tín dụng tối ưu (Credit Limit Management - CLM)

Chuyển dịch từ cấp hạn mức theo rule tĩnh sang bài toán **Regression** ($\text{recommended\_credit\_limit} = f(\text{hành vi} + \text{hồ sơ KH})$) đóng vai trò gợi ý cho Business/Risk áp dụng cùng policy, cap và floor:

* **4 nguồn dữ liệu DWH hợp nhất thành bảng `limit_model_base` (1 dòng = 1 khách hàng – 1 tháng):**
  1. `card_transactions`: Chi tiêu bình quân, tần suất, giao dịch online/offline.
  2. `card_limits / monthly_usage`: Hạn mức lịch sử (vừa là input vừa là proxy cho label gốc) và tỷ lệ sử dụng hạn mức (**Utilization**).
  3. `account_transactions`: Dòng tiền thực tế đổ vào tài khoản (**Inflow**) để đánh giá năng lực trả nợ thực thay cho thu nhập khai báo thường thiếu hoặc thiếu tin cậy.
  4. `customers`: Tuổi, nghề nghiệp, thu nhập khai báo, phân khúc thẻ, tenure, trạng thái thẻ.
* **Làm sạch dữ liệu:** Lọc bỏ thẻ mở `< 3 tháng`, khách hàng đã `charge-off`, trạng thái không `ACTIVE`; dùng `inflow` làm proxy cho `effective_income` kèm cờ `declared_income_missing`; clip outlier chi tiêu ở mức `1%–99%`.
* **Feature Engineering chuyên sâu:**
  * *Rolling trung bình chi tiêu & utilization (3/6/12 tháng):* Phân biệt khách duy trì utilization cao liên tục (hạn mức đang là nút cổ chai) với khách chỉ chi tiêu đột biến 1 tháng.
  * *Trend chi tiêu:* Tỷ lệ chi tiêu tháng hiện tại so với trung bình các tháng trước (`> 1` tăng, `≈ 1` ổn định, `< 1` giảm).
  * *Cấu trúc chi tiêu:* `spend_per_txn` (chi ít giao dịch lớn vs. nhiều giao dịch nhỏ), `online_ratio`.
  * *Năng lực tài chính:* `Income-to-limit ratio` (thu nhập cao nhưng limit thấp → có dư địa tăng hạn mức).
* **Validation:** Dùng *Time-based split*; đánh giá bằng **MAE, RMSE, $R^2$** kết hợp **Sanity check phân phối** (so sánh Mean, Median, Std, Min/Max giữa Actual và Predicted) và kiểm tra tính công bằng theo từng nhóm `card_segment`, `age_bin`.

### 9.2. Các mô hình liên quan trong vòng đời khách hàng ngân hàng

* **Survival Analysis (Phân tích sống còn):** Giải quyết bài toán *time-to-event* (thời điểm vỡ nợ, tất toán sớm, rời bỏ dịch vụ) và xử lý tự nhiên dữ liệu bị kiểm duyệt phải (*right-censoring* — khách hàng đang active chưa xảy ra sự kiện). Các mô hình gồm *Kaplan-Meier*, *Cox Proportional Hazards (CoxPH)*, *Random Survival Forest*, *DeepSurv*; đánh giá bằng **C-index** và **Integrated Brier Score (IBS)**.
* **Predictive CLV (Customer Lifetime Value):** Kết hợp mô hình **BG-NBD** (dự đoán số giao dịch tương lai) và **Gamma-Gamma** (dự đoán giá trị trung bình mỗi giao dịch) cùng mô hình Survival.
* **Uplift Modeling (Causal Inference):** Đo lường tác động nhân quả thuần của chiến dịch lên từng cá nhân bằng các *Meta-learners* (**T-learner, X-learner, S-learner**) để phân loại 4 nhóm khách hàng (*Persuadables, Sure Things, Lost Causes, Do-Not-Disturb*), tránh lãng phí ngân sách vào nhóm tự nhiên sẽ chuyển đổi hoặc gây phản tác dụng.
