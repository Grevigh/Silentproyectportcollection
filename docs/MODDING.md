# Ganti model dengan AI / AI character mods

## Bahasa Indonesia

Pilih **SH3 → MODS** untuk Heather atau **SH2 → MODS** untuk James. Game yang dipilih menentukan karakter pengganti. SH4 masih berupa uji mesh manual. AI dipakai di luar launcher. Tombol **Copy prompt** hanya menyalin teks; pemasangan tulang dan preview berjalan lokal di HP.

### Bikin karakter 3D

1. Buka **Edit → AI mod guide → New 3D model**. Untuk James, formulir langsung terbuka. Isi deskripsi, misalnya `seorang pendaki dengan jaket hujan hijau dan sepatu bot`. Tekan **Copy prompt**.
2. Tempel di alat pembuat model 3D seperti Meshy atau Tripo. Unduh **GLB** dengan tekstur tertanam. Pilih T-pose, tanpa kompresi mesh. Kalau belum punya APK, gunakan contoh prompt di bawah.
3. Kembali ke menu utama MODS, tekan **Import**, pilih model. Geser untuk memutar, cubit untuk zoom. Coba **Edit → Walk** dan **Run**. Preview gerak adalah simulasi; cek lagi dalam game.
4. Jika baju ikut ketarik saat kaki bergerak, cek apakah mesh kedua kaki menyatu. Untuk Heather, periksa **Edit → Joints & weights** dan koreksi bobot. Tekan **Save rig & preview**, lalu **Back → Apply**. Untuk mesh yang menyatu, perbaiki model sumber dulu.
5. Tekan **Apply** setelah impor atau perubahan terakhir, lalu buka ulang game. **Restore original** melepas model pengganti saat game dibuka ulang; model impor tetap tersedia di preview.

```text
Create one full-body 3D game character: [YOUR CHARACTER]. Use a Y-up T-pose,
arms horizontal, palms down, feet apart. Leave clear gaps between limbs and
torso. Use fitted clothing and clean edge loops at hips, knees and elbows.
No props or floor. Aim for 15,000 triangles. Export uncompressed GLB 2.0
with UVs and one embedded base-color PNG.
```

### Menguji ulang mod lama

**Source rig** berarti ada bobot dari tulang yang dikenali, **Mapped rig** berarti pemetaan diperkirakan dari pengaruh tulang, dan **Auto-rig** berarti bobot dibuat dari bentuk dan sambungan mesh. Seperti [pemetaan tulang HCTP](https://github.com/PotatoRecomp/HCTP-PS2Recomp/blob/85ff479b9028b33446396926d595f19a90e80822/src/game/glb_model.cpp#L494-L507), tulang tambahan dapat mengikuti induk terdekat. Hasilnya tetap disesuaikan ke 15 sendi Studio dan maksimal dua pengaruh per vertex.

Buka MODS lagi lalu tekan **Apply** untuk membangun ulang mod lama. Jika muncul **Edited rig**, bobot tersimpan masih diprioritaskan. Untuk mencoba hasil otomatis, pilih **Edit → Joints & weights → Reset auto-rig**. Gunakan **Undo** sebelum menyimpan jika ingin kembali. **Save rig & preview** menimpa edit lama; setelah itu pilih **Back → Apply** dan buka ulang game.

### Bagikan sebagai ZIP

```text
Pendaki.zip
└── model.glb
```

Gunakan satu GLB atau VRM berbasis GLB 2.0 yang kompatibel, langsung atau dalam ZIP. Maksimal 48 MiB setelah dibuka dan 64 entri ZIP. Tekstur harus tertanam. File `.gltf` dengan `.bin` terpisah perlu dikonversi dulu. `pack.toml` tidak dibaca. **Export original GLB** menyalin berkas impor; edit bobot lokal tidak ikut.

### Ganti warna atau detail Heather tanpa mengganti model

1. Kalau ada GLB aktif, tekan **Restore original**. Di **Edit → PNG textures**, pilih satu map lalu **Export original PNG**.
2. Buka **AI mod guide → Edit a PNG texture**, pilih nomor map yang sama, isi ide dan salin prompt. Kirim prompt dan PNG ke editor gambar AI. Contoh untuk Map 1:

```text
Repaint the jacket dark green on this flat UV texture. Preserve the alpha
channel and every seam and edge at the original pixel coordinates. Return
a 512 x 512 PNG without cropping, rotating, adding text or rendering a person.
```

3. Cek ukuran persis: Map 1–2 **512 × 512**, Map 3 **512 × 1024**, Map 4 **256 × 256**. Jika garis jahitan bergeser, mulai lagi dari PNG asli. Pilih **PNG textures → map yang sama → Import PNG** dan buka ulang SH3. Untuk membatalkan, pilih **Restore this map**.

### Pakaian PC dan Xbox

- **SH3 → MODS → Edit → PNG textures**: Map 2 (512 × 512) adalah rompi putih. Warnai bagian atas; tangan dan mata juga ada di bawahnya. Map 1 memuat tudung, Map 3 rok dan sepatu. Untuk kostum lain pilih nama kostum, impor PNG 512 × 512 lalu kenakan kostum yang sesuai di game. Setiap impor mengganti kedua salinan tekstur pakaian. Alur ekspor/edit/impor mengikuti [SH3X](https://github.com/316austin316/Silent-Hill-3-Modding).
- **SH3 → MODS → Edit → Import PC mod**: ekstrak `chrpl.arc` dari mod PC lebih dulu. Harus cocok dengan ukuran dan tabel direktori arsip retail (164.846.492 byte). Salinan privat ini diprioritaskan di atas GLB dan PNG. **Remove PC mod** mengembalikan konfigurasi sebelumnya. Ini tidak memasang DLL atau patch EXE.
- **SH2 → MODS → Edit → PNG clothing**: jaket dan tangan James, PNG 512 × 512. Lepas GLB untuk melihat kostum asli. **SH4 → MODS → Edit → PNG clothing**: baju Henry 256 × 256 dan lengan 256 × 128, masing-masing dikonversi ke palet Xbox 256 warna. Format Henry mengacu pada [dokumentasi plugin SH4 Xbox](https://github.com/Sparagas/Silent-Hill/blob/main/Noesis%20-%20Python%20Plugins/tex_sh4_textures.py).
- Buka ulang game setelah mengimpor. Tidak perlu **Apply** untuk PNG. Untuk membatalkan, pilih slot yang sama dan pulihkan tekstur asli. ISO dan arsip game asli tidak ditulis ulang.

## English

Select SH3 (Heather) or SH2 (James) in the launcher. In **MODS → Edit → AI mod guide**, describe the character and copy the prompt into an external 3D tool. Download an uncompressed, textured GLB. Import one self-contained GLB or compatible binary VRM directly or in a ZIP (48 MiB unpacked, up to 64 entries). The selected game sets the target. Rig fitting runs locally.

Check **Edit → Walk / Run**, then **Back → Apply** and restart the game. Heather also supports **Joints & weights**; save and apply again after editing. **Restore original** disables the override on restart.

For original Heather textures, disable any model override, export a map under **Edit → PNG textures**, and copy the matching map prompt in **AI mod guide**. Edit the PNG externally, preserve dimensions and UV layout, import into the same slot and restart SH3. Use **Restore this map** to undo.
