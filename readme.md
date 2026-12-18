# Link Demo
<https://indonlu-terma.streamlit.app>

# Panduan Menjalankan Proyek

Ada **dua cara** menjalankan proyek ini. Hasilnya sama, jadi **pilih salah satu saja, jangan keduanya**.

| Opsi | Cocok untuk | File yang dijalankan |
|------|-------------|----------------------|
| A. Python lokal | Menjalankan di komputer sendiri | `main.py` |
| B. Google Colab | Tanpa setup lokal / butuh GPU gratis | `colab.ipynb` |

---

## Opsi A: Python Lokal

> Jalankan `main.py` lewat terminal. Pastikan environment sudah disiapkan terlebih dahulu.

### 1. Buat virtual environment

```bash
python -m venv venv
```

### 2. Aktifkan virtual environment

- **Windows (CMD / PowerShell):**

  ```bash
  venv\Scripts\activate
  ```

- **Linux / macOS:**

  ```bash
  source venv/bin/activate
  ```

### 3. Install dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan program

```bash
python main.py
```

---

## Opsi B: Google Colab

> Tidak perlu membuat venv atau install dependensi secara lokal.

1. Buka [Google Colab](https://colab.research.google.com).
2. Upload `colab.ipynb` (menu **File → Upload notebook**).
3. Jalankan semua cell (menu **Runtime → Run all**).

---

## Catatan

- **Jangan menjalankan Opsi A dan B sekaligus.** Keduanya menghasilkan hasil yang sama, jadi menjalankan keduanya hanya membuang waktu.
- Jika memakai Opsi A, venv harus aktif setiap kali membuka terminal baru.
- Nama file dependensi default adalah `requirements.txt`. Sesuaikan jika namanya dirubah.
