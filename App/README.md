# NutriScan

Aplikasi Streamlit untuk mengenali minuman kemasan dan memperkirakan kandungan gulanya.

## Konfigurasi rahasia

Jangan menyimpan API key atau password admin di source code, file contoh yang nyata, atau commit Git. Aplikasi membaca konfigurasi dari environment variable atau Streamlit secrets:

```toml
# .streamlit/secrets.toml (lokal; file ini diabaikan Git)
GEMINI_API_KEY = "isi_dengan_api_key_milikmu"
NUTRISCAN_ADMIN_USERNAME = "username_admin"
NUTRISCAN_ADMIN_PASSWORD = "gunakan_password_unik_minimal_12_karakter"
```

Untuk deployment, masukkan nilai tersebut melalui pengelola secrets milik platform. Jangan mengunggah `secrets.toml`, `.env`, database lokal, atau bobot model yang tidak berlisensi untuk dibagikan.

Tanpa `GEMINI_API_KEY`, fitur identifikasi Gemini tidak tersedia. Tanpa kedua kredensial admin, login panel manajemen ditolak; tidak ada kredensial bawaan.

## Sebelum publikasi

- Tinjau perubahan dan riwayat Git untuk memastikan tidak ada rahasia yang pernah masuk commit. Menghapus rahasia dari versi saat ini tidak menghapusnya dari riwayat; cabut/rotasi kredensial yang pernah terpublikasi.
- Pastikan CSV katalog produk memang boleh dipublikasikan dan tidak berisi data pribadi.
- File `database.py` diperlukan oleh aplikasi dan panel admin, tetapi belum tersedia pada direktori proyek ini. Tambahkan modul tersebut sebelum menjalankan aplikasi.
