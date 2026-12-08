# Churn DSS — Web app (FastAPI + HTML/CSS/JS)

Giao diện web thay thế cho `app.py` (Streamlit). Logic dự báo, phân bổ ILP, so sánh kịch bản và SHAP được port nguyên từ `app.py` sang `web/core.py` (không import Streamlit), nên kết quả khớp số học với app Streamlit. Không huấn luyện lại, không đổi mô hình/ngưỡng; mô hình được kiểm sha256/schema theo `models/deployment_rf_v1.json` trước khi nạp.

## Chạy (một cú nhấp)

Nhấp đúp shortcut **Churn DSS** trên Desktop (hoặc `Mo web Churn DSS.lnk` ở thư mục gốc dự án). Không cần mở PowerShell hay gõ địa chỉ:

- Shortcut chạy `.venv\Scripts\pythonw.exe web\launch.pyw` — không hiện cửa sổ console. Lần đầu mất khoảng 15–20 giây để nạp mô hình, dữ liệu và population, sau đó trình duyệt mặc định tự mở trang web.
- Nhấp lần nữa khi web đang chạy (hoặc đang khởi động) chỉ mở thêm tab, không chạy server thứ hai. Cổng mặc định 8000; nếu chương trình khác đang chiếm thì tự dùng cổng trống kế tiếp (đến 8010).
- **Tự tắt**: mỗi tab gửi `/api/ping` 20 giây/lần; đóng hết tab khoảng 90 giây thì server tự dừng. Hoặc bấm nút **Tắt web** trên thanh menu để dừng ngay.
- Lỗi khởi động hiện hộp thoại báo lý do; chi tiết ghi trong `web/launcher.log`.

Shortcut chứa đường dẫn tuyệt đối của máy cài đặt (không đưa lên git); chuyển thư mục dự án hoặc sang máy khác thì tạo lại shortcut (Target `<thư mục>\.venv\Scripts\pythonw.exe`, Arguments `"<thư mục>\web\launch.pyw"`, Start in `<thư mục>`, icon `web\static\icon.ico`).

### Chạy thủ công (dự phòng)

Từ thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m pip install -r web\requirements-web.txt
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000`, dừng bằng Ctrl+C (cách này không tự tắt khi đóng tab). Font Inter và Chart.js tải qua CDN nên trình duyệt cần Internet; API vẫn chạy offline.

Tự kiểm số W0/B20 (theo README gốc): `.\.venv\Scripts\python.exe -m web.core`

## Cấu trúc

| Tệp | Vai trò |
|---|---|
| `core.py` | Logic thuần port từ `app.py`: nạp model + kiểm hash, dự báo/phân tầng, population V/E, ILP HiGHS, baseline, kịch bản, xuất Excel, SHAP |
| `server.py` | FastAPI: các endpoint JSON + phục vụ `static/` tại `/` |
| `launch.pyw` | Trình khởi động một cú nhấp: kiểm server đang chạy, chọn cổng, mở trình duyệt, tự tắt khi hết tab |
| `static/` | Trang đơn (hash routing), `css/app.css`, `js/app.js`; không cần build |

## API

| Method | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/api/overview` | KPI (số KH, tỷ lệ rời bỏ, ROC-AUC Test, ngưỡng) và tỷ lệ rời bỏ theo Geography, Gender, nhóm tuổi, NumOfProducts, IsActiveMember |
| POST | `/api/predict` | Dự báo một khách hàng (JSON 10 trường) |
| POST | `/api/predict/batch` | Dự báo hàng loạt từ CSV (multipart `file`, tối đa 10 MB) |
| GET | `/api/predict/sample.csv` | CSV mẫu |
| POST | `/api/optimize` | `{budget (VNĐ), scope: test|all}` → Z, chi phí, số KH theo phương án, bảng phân bổ |
| GET | `/api/optimize/export?budget=&scope=&fmt=csv|xlsx|json` | Xuất CSV / Excel / cấu hình JSON |
| POST | `/api/scenarios` | `{budgets: [triệu VNĐ], scope}` → ILP vs Heuristic vs Highest Risk vs Random (30 seed) |
| GET | `/api/scenarios/export?budgets=10,20&scope=` | Bảng so sánh CSV |
| GET | `/api/ping` | Tab báo còn mở (dùng cho tự tắt) |
| POST | `/api/shutdown` | Tắt server; chỉ nhận từ 127.0.0.1 với header `X-Churn-DSS: 1` |
| GET | `/api/shap?pos=` | Tầm quan trọng mean\|SHAP\| và waterfall của khách hàng thứ `pos` (0–199) |

## Bảo mật

- Server chỉ bind `127.0.0.1`; `TrustedHostMiddleware` chỉ nhận Host `127.0.0.1`/`localhost` (chặn DNS rebinding); tắt `/docs`, `/openapi.json`.
- `/api/shutdown` chỉ nhận từ 127.0.0.1 kèm header `X-Churn-DSS: 1` (trang web lạ không gửi được vì cần preflight CORS, server không bật CORS).
- Upload CSV tối đa 10 MB; dữ liệu đầu vào kiểm miền giá trị như `app.py`.
- Mô hình joblib (pickle) chỉ nạp tệp cục bộ sau khi khớp sha256 trong `models/deployment_rf_v1.json`; không nạp joblib từ nguồn không tin cậy.
- Chart.js và font Inter tải từ CDN (jsDelivr, Google Fonts).

## Lưu ý diễn giải

- V và Z là điểm proxy theo giả định mô phỏng, không phải lợi nhuận hay ROI VNĐ.
- SHAP đọc từ `results/shap/rf_shap.npz` (200 KH Test, RF cơ sở lớp 1 — trùng `compute_shap(200)` của `app.py`); không giải thích xác suất sau sigmoid và không suy ra nhân quả.
- Phạm vi "Toàn bộ" chứa dự báo in-sample, chỉ dùng mô phỏng phân bổ.
