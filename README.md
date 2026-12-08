# Dự báo rời bỏ khách hàng và tối ưu ngân sách chăm sóc

Đồ án môn Hệ hỗ trợ quyết định (DSS). **Nguyễn Nguyên Khôi — MSSV 65131520**.

Ứng dụng hiện dùng **Random Forest hiệu chuẩn sigmoid** và SciPy MILP/HiGHS để phân bổ Email/Call/Voucher. V và Z là điểm proxy theo giả định mô phỏng, không phải lợi nhuận/ROI hay hiệu quả can thiệp đã đo. Các kết quả XGBoost lịch sử được giữ riêng.

## Cài đặt và chạy

Môi trường đã kiểm: Windows x64, CPython 3.14.5, `.venv` dự án; phiên bản thư viện trong `requirements.txt`.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

Mở `http://127.0.0.1:8501`, dừng bằng Ctrl+C (hoặc chạy trực tiếp `streamlit run app.py` sau khi kích hoạt môi trường). Cài mới cần Internet hoặc bộ wheel tương ứng. Run All mới dùng kernel Jupyter thật từ `.venv` trên bản sao cô lập, chưa phải cài mới trên máy khác. `pip check` đạt. Cảnh báo sklearn 1.9.0/1.9.1 của artifact XGB lịch sử giữ trong bằng chứng; chỉ nạp joblib tin cậy.

| Trang | Chức năng |
|---|---|
| Dashboard | KPI và mô tả dữ liệu |
| Churn Prediction | Form từng khách hàng hoặc CSV, xác suất và phân tầng |
| Budget Optimization | Ngân sách không âm, mặc định 20 triệu; CSV/Excel/metadata |
| Scenario Comparison | So ILP, Heuristic gain/cost, Highest Risk và Random |
| Explainable AI | SHAP xác suất lớp 1 RF cơ sở trước sigmoid; không suy ra nhân quả |

CSV cần đủ 10 cột: `CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary`. Có thể kèm CustomerId duy nhất/cột ghi chú; tải mẫu trong app. Dòng thiếu feature được cảnh báo và loại; không còn dòng hợp lệ thì dừng. Numeric sai kiểu, inf/ngoài miền bị chặn. CreditScore 300–900, Age 18–100, Tenure 0–10, Balance/Salary 0–1.000.000, Products 1–4, hai biến nhị phân 0/1; trường nguyên phải nguyên. Category lạ được OHE `ignore` xử lý kỹ thuật, không xác nhận hợp nghiệp vụ.

## Giao diện web HTML (FastAPI)

Ngoài app Streamlit (`app.py`, vẫn giữ nguyên), thư mục `web/` cung cấp giao diện web HTML/CSS/JS thuần với backend FastAPI. `web/core.py` port nguyên logic của `app.py` (kiểm hash model, dự báo, V/E, ILP HiGHS, baseline, SHAP), nên số liệu khớp app Streamlit: W0/B20 Test chi 17,98 triệu cho 1496 khách, Z≈4809,40; all chi 20 triệu cho 1900 khách, Z≈15746,15. Mọi số liệu đọc từ đầu ra của notebook (`data/`, `models/`, `results/`), không chạy lại notebook và không huấn luyện lại.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r web\requirements-web.txt
& .\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

Hoặc mở một cú nhấp bằng `.venv\Scripts\pythonw.exe web\launch.pyw` (đặt làm shortcut trên máy cài đặt): không hiện console, tự chọn cổng trống, tự mở trình duyệt, tự tắt khoảng 90 giây sau khi đóng hết tab hoặc khi bấm "Tắt web". Năm trang: Tổng quan, Dự báo rời bỏ, Tối ưu ngân sách, So sánh kịch bản, Giải thích SHAP. Server chỉ nghe 127.0.0.1. Chi tiết tại `web/README.md`.

## Mô hình và quy tắc

- Dữ liệu `data/Churn_Modelling.csv`: 10.000 dòng/14 cột. CustomerId chỉ để đối chiếu; RowNumber/Surname không là đặc trưng. Đây là bộ dữ liệu mô phỏng công khai thường được phân phối trên Kaggle với tên "Churn Modelling" (khách hàng ngân hàng châu Âu); chưa xác minh phiên bản phát hành và giấy phép gốc, cần ghi nguồn khi tái sử dụng.
- Split phân tầng seed42: Train7000/Validation1500/Test1500. Nghiên cứu mới chia Validation thành calibration750/selection750 seed43. Base fit Train; sigmoid fit calibration; model/ngưỡng chọn trên selection và khóa trước Test. Test đã từng được xem trong lịch sử.
- Engine `rf_sigmoid_teacher_v1`; artifact `models/rf_sigmoid_teacher_v1.joblib`; ngưỡng `0.2434928578543401`; deployment/hash tại `models/deployment_rf_v1.json`. App kiểm hash/schema trước nạp; artifact/ngưỡng XGB cũ không thay RF.
- Mức rất cao tại `t+(1-t)/2`. Ngưỡng không lọc population tối ưu: Test1500 hoặc all10000. All có dự báo in-sample, chỉ dùng mô phỏng phân bổ.
- V min–max theo Train, clip[0,1], nhân100 thành điểm[0,100]. W0 Balance/Products/Active/Tenure=(0,50;0,20;0,20;0,10).
- E Beta, μ=(0,15;0,35;0,65), concentration10, trung bình30seed42–71. Giữ ánh xạ ID theo thứ tự dòng gốc.
- Email/Call/Voucher=5000/20000/50000VNĐ; capacity Email theo population, Call100, Voucher200; mỗi khách tối đa1action. Random30kế hoạch, mỗi kế hoạch chấm30Eseed.
- Z_ref dùng V(W0) khi so trọng số; Effect_STD/Allocation_STD tách riêng, ddof1; không quy đổi Z/V thành tiền.

## Notebook và cờ thực nghiệm

Mở `Doan_65131520.ipynb` từ thư mục gốc, chọn kernel `.venv/Scripts/python.exe` trong VS Code/Jupyter. Có thể đăng ký kernel:

```powershell
& .\.venv\Scripts\python.exe -m ipykernel install --user --name dss --display-name "Python (DSS)"
```

Một notebook có46cell/26cell code; cell sửa/thêm có `(đã sửa)`/`(mới)`.

| Cờ | Mặc định | Hành vi |
|---|---|---|
| RETRAIN_MODELS | False | Nhánh retrain lịch sử đã chặn bằng RuntimeError; nghiên cứu lại cần bản sao/protocol/run mới |
| RUN_FULL_SENSITIVITY | False | True chạy mới lưới **XGB lịch sử** 7weights×8budgets, không ghi đè reference |
| RUN_SHAP | True | Cờ tương thích lịch sử; mục7 hiện chỉ đọc SHAP XGB đã lưu, không tự tính lại1500mẫu |
| RUN_REPLAY_CALIBRATION | False | True tái giải8ILP selection, ghi thư mục mới |
| RUN_REPLAY_SUPPLEMENTARY | False | True tái chạy E/giá/scope632kế hoạch theo XGB khóa, ghi thư mục mới |
| RUN_REPLAY_RF_REFERENCE | False | True tạo riêng RF Test/all×8budgets tại W0, ghi thư mục mới |

Run All mặc định không fit model/chọn lại ngưỡng/ghi đè reference. Phần3–8 giữ XGB lịch sử: kiểm1848kế hoạch/55440điểm effect/56ILP và hiển thị9hình Việt. Phần10–15 đọc/kiểm nghiên cứu mới, hash RF, SHAP cơ sở RF200Test và ma trận hiện hành. Các engine không trộn thành một lưới nghiệm thu RF. Chỉ bật cờ nặng khi cần tạo lượt mới.

## Kết quả theo phiên bản

| Bộ | Phạm vi |
|---|---|
| results/sensitivity/reference/ | XGB lịch sử56ô/1848kế hoạch/55440điểm effect/56ILP; summary224hàng |
| results/sensitivity/rf_sigmoid_teacher_v1/ | RF Test/all×8budgets tạiW0;528kế hoạch/15840điểm effect/16ILP |
| Nghiên cứu calibration | RF/XGB Base/Sigmoid;8ILP selection tạiB5/B20 |
| Nhóm E/giá/scope | XGB khóa:632kế hoạch/106ILP; cộng calibration thành640kế hoạch/114ILP bổ sung |

RF sigmoid Test: Brier0,1036251163, AUC0,8585609438, AP0,6897248524, F10,6275071633. W0/B20: Test chi17,98triệu cho1496khách, Z≈4809,40; all chi20triệu cho1900khách, Z≈15746,15. XGB all/B20 lịch sử Z≈13636,24. Z dùng P khác nhau không chứng minh engine nào giữ chân tốt hơn.

Ba mức E/30seed cho thấy action có thể đổi dù Jaccard khách được chăm sóc bằng1. Giá đồng loạt+20% làm ILP đổi17,533%action, Z giảm≈0,714% trong thiết kế XGB cố định. Scope toàn bộ so lọc ngưỡng đã kiểm Test/all tạiB5/B20. Căn cứ OPT01v2 và FAILv1 được giữ, không xóa lịch sử để tăng PASS.

## Kiểm chứng và đầu ra

Ma trận hiện hành **59 PASS / 0 FAIL / 0 NOT RUN** trên59ID. Lượt RF mới kiểm10ca từng mở qua browser và oracle độc lập:21form,27biến thể CSV cùng mẫu tải lại,6nhánh tài nguyên,2nhánh lỗi SHAP có phục hồi. 49ca còn lại giữ phạm vi/bằng chứng phiên bản từng ca; không tuyên bố chạy mới cả59ca. Fixture có điều khiển không chứng minh lỗi phát sinh tự nhiên.

`results/system_testing/test_cases.csv` là ma trận hiện hành; `Verification_version`/`Evidence` phân biệt RF, kiểm hàm dùng chung và snapshot XGB. `evidence.zip` là chứng cứ lịch sử. Chứng nhận hiện hành tại `results/reproducibility/current_verification.json` phải khớp hash tệp đang đọc; manifest cũ chứng nhận snapshot cũ.

- `report.docx`: báo cáo học thuật và giới hạn theo phiên bản.
- `models/`: RF hiện hành cùng artifact lịch sử; deployment chỉ rõ artifact dùng.
- `results/sensitivity/`: cấu hình/population/summary/assignments/solver nén/manifest theo engine.
- `figures/sensitivity/reference/`:9hình Việt, catalog và CSV nguồn XGB lịch sử.
- `results/sensitivity/supplementary/`: dữ liệu đối chiếu mô hình, hiệu chuẩn, 3 mức E, chi phí và phạm vi phân bổ.
- `results/reproducibility/`: chứng nhận tổng hợp hiện hành và snapshot cũ.

Kế hoạch nén dùng−1=None,0=Email,1=Call,2=Voucher, cóID/index để dựng cost/gain. Không thay Z_ref bằng Z_native khi so weights. Gói gửi phải bỏ `.venv`, bản sao kiểm thử/cache/nhật ký/kế hoạch/bối cảnh nội bộ, giữ đủ dữ liệu/kết quả/hình được dẫn; không xóa bản làm việc gốc.

PASS chức năng/Run All không thay nghiệm thu thực địa, cài mới trên máy khác hoặc xác nhận mẫu khoa. Chưa có can thiệp xác thực E/chi phí/V; chưa khảo sát họ phân phối E khác, capacity, sai số calibration, nhiều giai đoạn hoặc dữ liệu thời gian. Không suy ra nhân quả hay mức chi tối ưu kinh doanh.
