mental_health_detection/
│
├── config/
│   └── config.yaml                 # Cấu hình (model, path, tham số)
│
├── data/
│   ├── raw/                        
│   │   └── KHẢO SÁT TÂM LÝ SINH VIÊN.xlsx      # Dataset gốc                       
|   |
│   ├── processed/                  # Sau khi tiền xử lý và chia train/test  sử dụng cho mô hình
|   |
│   └── dictionaries/               # Từ điển xử lý text để xử lý tiếng việt
│       ├── teencode_map.yaml
│       ├── stopwords_vi.txt
│       └── leetspeak_map.yaml
│
├── src/
│   ├── __init__.py
│
│   ├── pipeline/                   
│   │   ├── __init__.py
│   │   ├── step1_clean_text.py
│   │   ├── step2_normalize_unicode.py
│   │   ├── step3_handle_teencode.py
│   │   ├── step4_handle_emoji.py
│   │   ├── step5_handle_negation.py
│   │   ├── step6_word_segment.py
│   │   └── master_pipeline.py                  
│
│   ├── mo_hinh/
│   │   ├── __init__.py
│   │   ├── baseline_model.py       # mô hình base :Logistic, 
│   │   ├── bilstm_model.py           # Deep learning:....
│   │   └── phobert_model.py        # PhoBERT
│
│
├── models_best/                   # Lưu model tốt nhất
│
├── notebooks/
│   └── exploration.ipynb           file đọc dữ liệu ban đầu, khai phá
|
└── main.py