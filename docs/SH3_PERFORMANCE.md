# SH3 PC → Android ARM64: catatan audit performa

29 Desember 2026 · Acuan lokal `8418200`. Tautan di bawah menunjuk revisi sumber yang diperiksa. Audit ini membandingkan jalur kode tertentu, bukan benchmark delapan proyek atau integrasi dependensi baru.

## Dari panggilan x86 ke frame Vulkan

SH3 sudah dikompilasi statis ke ARM64. Panggilan Win32/D3D8 melewati [bridge](../engine/win32/win32_d3d8.cpp) ke [backend Vulkan](../engine/video/vk_backend.cpp). Perubahan di backend juga dapat memengaruhi game lain. Ukur biaya CPU, waktu menunggu gambar swapchain, dan waktu menyusun perintah secara terpisah.

| Sumber dan bagian yang dicek | Temuan dan keputusan untuk SH3 |
|---|---|
| [XRC](https://github.com/ps4star/XRC/blob/ef19e66f01acd371fd270dd4e93805bf750ec902/src/xrc.odin#L1342-L1406) · `x_devirt_load` | Profil per lokasi panggilan memilih satu atau dua target dominan. Target aktual tetap diperiksa sebelum panggilan langsung. [Generator lokal](../sdk/tools/recomp/codegen.cpp) sudah memanggil fungsi langsung jika alamat diketahui; target dinamis memakai `x86_icall`. Kumpulkan profil lokasi panggilan SH3 sebelum mengubah generator. PGO Clang di [CMake](../CMakeLists.txt) tidak otomatis menyediakan tabel target XRC. |
| [SwARc](https://github.com/JTM-rootstorm/SwARc/blob/9170ecc1ebea55ef48a0a7b9c10882711dd3c213/src/runtime/gfx/gpu_device.cpp#L297-L322) · `PipelineKey` | Kunci state 36 byte tanpa padding, terpisah dari identitas shader. `BuildPipelineKey` lokal juga memuat atribut vertex dan shader. Jangan menyalin layout 36 byte: cek bahwa state dinamis dihapus hanya bila command Vulkan penggantinya tersedia. Pantau jumlah pipeline unik per adegan. |
| [DMC-Android](https://github.com/sindufha/DMC-Android/blob/b7223131d4d5c1fad7ffa405fc2bc7d2d6380457/shims/d3d9_dxvk_bridge.cpp#L2384-L2398) · `StateBlock::Apply` | DMC membatalkan cache ketika DXVK mengubah state dari luar. Bridge D3D8 kita memutar ulang state block sendiri. Bug lokal ada di `Dev_DrawPrimitiveUP`: pengaturan culling khusus glyph ikut menulis `g_pc_rs[22]`. Perbaikan: ubah hanya salinan untuk draw teks. |
| [tboi-arm64](https://github.com/chenxukk-web/tboi-arm64/blob/fb163e1065cf3f9de1dfae423ebe0b3f0595cd3b/source/host_prof.c#L39-L64) · sampling CPU | Mencatat PC dan register pemanggil ARM64 untuk mencari fungsi mahal. [Benchmark arsip](https://github.com/chenxukk-web/tboi-arm64/blob/fb163e1065cf3f9de1dfae423ebe0b3f0595cd3b/tools/archives/bench_arch.c#L85-L103) memisahkan biaya inflate. Untuk SH3, ambil sampel saat loading dan gameplay secara terpisah; belum ada bukti bahwa dekompresi adalah penyebab jeda SH3. |
| [dxvk](https://github.com/doitsujin/dxvk/blob/104cf5c72298db77b12e86bb5159b1b6c077c1dc/src/dxvk/dxvk_pipemanager.cpp#L132-L158) · `DxvkPipelineWorkers` | Worker mendahulukan antrean prioritas tinggi. Di sini satu-satunya pemanggil `EnsurePipeline` memakai `allow_async=false`. Menyalakan async pada draw wajib bisa menghilangkan karakter selama kompilasi. Pertahankan warmup dan draw sinkron; buat worker dan cache kedua hanya ketika diminta. Kegagalan async tidak boleh disimpan sebagai pipeline null. |
| [Granite](https://github.com/Themaister/Granite/blob/efc0d336c24ddeb344cf916e663d174a79d8e38c/renderer/render_graph.cpp#L1246-L1284) · `should_merge` | Penggabungan pass dibatasi dependensi, misalnya kebutuhan mipmap. `BeginRender` kita menggunakan ulang pass untuk attachment yang kompatibel. Ukur pergantian target dan transisi depth sebelum mencoba penggabungan tambahan; jangan gabungkan pass yang membaca hasil sebelumnya sebagai tekstur. |
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/blob/0f1a757da579831283413295cc7f3b47eb521c77/include/vk_mem_alloc.h#L14847-L14882) · `GetHeapBudgets` | Estimasi penggunaan heap memperhitungkan perubahan alokasi sejak pembacaan driver. Backend kita mengecek `VK_EXT_memory_budget` setiap 120 present dan menurunkan anggaran tekstur saat tekanan tinggi. Ukur puncak memori dan frekuensi upload ulang sebelum mengganti allocator. |
| [Vulkan-Samples](https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/descriptor_management/descriptor_management.cpp#L78-L96) · descriptor management | Sampel memisahkan strategi cache descriptor dari alokasi banyak objek dalam satu buffer. Backend sudah memakai upload ring dan cache per frame slot; SH3 juga mengalokasikan 16 set sekaligus. Ukur hit/miss dan reset akibat `view_gen_`, bukan hanya panggilan alokasi. |

## Verifikasi dan batas hasil

- Tes host menjalankan setter D3D8 dan override glyph untuk CW serta CCW, kemudian meminta `CULL_NONE`. Sebelum patch, kedua urutan meninggalkan state salah; sesudah patch, keduanya benar.
- Tes worker dengan Vulkan tiruan mencakup profil nonaktif, gagal membuat cache, start berulang, stop, hasil null, dan hasil duplikat. Log `async_pso_capable` menyatakan kemampuan profil, bukan aktivitas worker.
- Log perangkat sebelum patch (`silenthill3_051.log`, Mali-G57) mencatat warmup 44/44 dalam 88,9 ms dan glyph pass pada 13,56 detik. Tidak ada hasil FPS pascapatch dari perangkat.

## Profil CPU SH3 (`icall:`)

Aktifkan verbose log, masuk game, muat save, diam 10 detik lalu jalan/lari di rute yang sama selama 30–60 detik. Catat waktu mulai tiap fase. Ambil `sh3/logs/silenthill3_NNN.log` terbaru dan pasangkan `icall:` dengan `perf:` tepat di atasnya. Pisahkan interval loading, transisi, dan gameplay berdasarkan waktu tadi. Ulangi dengan verbose mati untuk mengukur performa tanpa sampling.

- Mulai present pertama, hanya thread `Pace()` yang dihitung. `calls` menghitung CALL dinamis yang masuk selama interval, termasuk yang belum kembali. JMP, CALL langsung, callback runtime dan aktivitas sebelum present pertama tidak dihitung. Build ulang lewat `build.sh` dengan `assets/sh3_pc/sh3.exe` agar generator baru dipakai.
- `samples` adalah sampel yang kembali dalam interval yang sama (jarak acak 1–1024 panggilan). Unwind dan sampel lintas interval dilewati. `pairs` maksimal 512; `dropped` menandakan tabrakan tabel penuh pada jalur pencarian atau kegagalan jam. Hindari menyimpulkan dominasi dari interval yang kehilangan data.
- `freq` = pasangan paling sering tersampel; `cpu` = pasangan dengan akumulasi waktu CPU sampel terbesar; `freq+cpu` bila sama. `ret` alamat kembali x86, `target` alamat tujuan guest atau thunk host/kernel. Cocokkan thunk host dalam sesi yang sama karena urutan registrasi bisa berubah. `hits` = sampel pasangan / seluruh sampel dari `ret` tersebut.
- `cpu_us` dan `avg_us` mengukur total dan rata-rata CPU thread pada sampel, termasuk dispatch dan fungsi turunan. Estimasi biaya minimum baca jam (`clock_ns`) dikurangi per sampel, tetapi pengukuran fungsi sangat singkat tetap berisik. Bukan waktu tunggu GPU atau total seluruh frame. Jangan jumlahkan panggilan bertingkat. Periksa konsistensi di banyak interval; satu sampel mahal belum cukup untuk mengganti fungsi.

## Uji pembanding di HP

1. Gunakan save, rute, pengaturan 100%/60 FPS, dan model yang sama. Uji terpisah dengan Heather asli dan satu mod. Jangan campur peluncuran pertama dengan peluncuran yang sudah punya cache.
2. Lewati dialog/subtitle lalu putar kamera di depan karakter, cek sisi depan/belakang mesh, bayangan dan inventory. Ulangi rute tiga kali per build.
3. Bandingkan `perf:` pada rentang serupa: `avg`, `max`, `over`, `rec`, `acq`, `wait`, `drw`, `rp`, `tex`, `pso`. Pisahkan rotasi layar atau `surface lost`. Nilai `gpu 0.0` bukan bukti GPU menganggur bila timestamp query mati.
4. Jika `rec` tinggi dengan `pso=0`, profilkan bridge dan perekaman command. Jika `acq`/`frm` dominan, periksa present dan beban GPU. Jika hanya mesh mod yang meregang saat bergerak, uji bobot dan pasangan tulang di [StudioHeather](../android/src/main/java/com/shcollection/port/StudioHeather.java), terpisah dari cache renderer.
