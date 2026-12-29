package com.shcollection.port;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/** One complete override directory per ZIP. The native loader reads active.txt at boot. */
final class Sh3Mods {
    static final String MANUAL = "manual", OFF = "off";
    private static final long MAX_BYTES = 2L * 1024 * 1024 * 1024;
    private final File root, packs, originals, selection;

    Sh3Mods(File game) {
        root = new File(game, "mods");
        packs = new File(root, "packs");
        originals = new File(game, "data");
        selection = new File(root, "active.txt");
    }

    static final class Pack {
        final String id, title, detail;

        Pack(String id, String title, String detail) {
            this.id = id;
            this.title = title;
            this.detail = detail;
        }
    }

    private static String readLabel(File file) throws IOException {
        if (file.length() > 512) throw new IOException("Nama paket terlalu panjang");
        return new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8).trim();
    }

    String active() throws IOException {
        return selection.isFile() ? readLabel(selection) : MANUAL;
    }

    private static Pack describe(File dir, String id, String title) {
        File[] files = new File(dir, "data").listFiles(f -> f.isFile() && f.length() > 0
                && f.getName().toLowerCase(Locale.ROOT).endsWith(".arc"));
        if (files == null || files.length == 0) return null;
        Arrays.sort(files);
        long bytes = 0;
        for (File file : files) bytes += file.length();
        String names = files.length > 2 ? files.length + " arsip" : files[0].getName()
                + (files.length == 2 ? ", " + files[1].getName() : "");
        return new Pack(id, title, names + "  ·  " + (bytes >> 20) + " MiB");
    }

    List<Pack> list() throws IOException {
        List<Pack> items = new ArrayList<>();
        File[] dirs = packs.listFiles(f -> f.isDirectory() && f.getName().matches("[0-9a-f]{32}"));
        if (dirs != null) for (File dir : dirs) {
            File label = new File(dir, "name.txt");
            if (!label.isFile()) continue;
            Pack pack = describe(dir, dir.getName(), readLabel(label));
            if (pack != null) items.add(pack);
        }
        items.sort(Comparator.comparing(p -> p.title, String.CASE_INSENSITIVE_ORDER));
        Pack manual = describe(root, MANUAL, "Mod manual");
        if (manual != null) items.add(0, manual);
        items.add(0, new Pack(OFF, "Original", "Tanpa mod"));
        return items;
    }

    void select(String id) throws IOException {
        if (!OFF.equals(id) && !MANUAL.equals(id) && (!id.matches("[0-9a-f]{32}")
                || !new File(new File(packs, id), "data").isDirectory())) {
            throw new IOException("Paket tidak ditemukan");
        }
        Files.createDirectories(root.toPath());
        File tmp = File.createTempFile("active-", ".tmp", root);
        try {
            Files.write(tmp.toPath(), id.getBytes(StandardCharsets.US_ASCII));
            Files.move(tmp.toPath(), selection.toPath(), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
        } finally {
            tmp.delete();
        }
    }

    private static void removeTree(File file) throws IOException {
        if (file.isDirectory() && !Files.isSymbolicLink(file.toPath())) {
            File[] children = file.listFiles();
            if (children != null) for (File child : children) removeTree(child);
        }
        Files.deleteIfExists(file.toPath());
    }

    void remove(String id) throws IOException {
        if (!id.matches("[0-9a-f]{32}") || id.equals(active())) throw new IOException("Paket masih aktif");
        removeTree(new File(packs, id));
    }

    private static long copy(InputStream in, File file, long limit, CRC32 crc) throws IOException {
        long count = 0;
        byte[] buffer = new byte[128 * 1024];
        try (FileOutputStream out = new FileOutputStream(file)) {
            for (int n; (n = in.read(buffer)) != -1;) {
                count += n;
                if (count > limit) throw new IOException("Ukuran paket melebihi batas");
                if (crc != null) crc.update(buffer, 0, n);
                out.write(buffer, 0, n);
            }
        }
        return count;
    }

    private static void validate(File file) throws IOException {
        try (RandomAccessFile arc = new RandomAccessFile(file, "r")) {
            int magic = arc.readInt();
            if (file.getName().equals("arc.arc")) {
                if ((magic >>> 8) == 0x1f8b08 && arc.length() > 18) return;
            } else if (magic == 0x07050320) {
                int count = Integer.reverseBytes(arc.readInt());
                if (count > 0 && count <= 65536 && 16L + count * 16L <= arc.length()) {
                    arc.seek(16);
                    for (int i = 0; i < count; i++) {
                        long offset = Integer.toUnsignedLong(Integer.reverseBytes(arc.readInt()));
                        arc.skipBytes(4);
                        long size = Integer.toUnsignedLong(Integer.reverseBytes(arc.readInt()));
                        arc.skipBytes(4);
                        if (offset + size > arc.length()) throw new IOException("Arsip terpotong: " + file.getName());
                    }
                    return;
                }
            }
        }
        throw new IOException("Format arsip SH3 tidak cocok: " + file.getName());
    }

    String importZip(InputStream source, String displayName, File cache) throws IOException {
        // ZipFile needs random access; a document provider may only supply a pipe.
        File tmp = File.createTempFile("sh3-", ".zip", cache);
        try {
            copy(source, tmp, MAX_BYTES, null);
            try (ZipFile zip = new ZipFile(tmp)) {
                return extract(zip, displayName);
            }
        } finally {
            tmp.delete();
        }
    }

    private String extract(ZipFile zip, String displayName) throws IOException {
        Files.createDirectories(packs.toPath());
        File staging = Files.createTempDirectory(packs.toPath(), ".import-").toFile();
        boolean complete = false;
        try {
            File data = new File(staging, "data");
            Files.createDirectory(data.toPath());
            String title = displayName.replaceFirst("(?i)\\.zip$", "");
            List<String> keys = new ArrayList<>();
            long remaining = MAX_BYTES;
            for (Enumeration<? extends ZipEntry> it = zip.entries(); it.hasMoreElements();) {
                ZipEntry entry = it.nextElement();
                String path = entry.getName().replace('\\', '/');
                if (entry.isDirectory() || path.startsWith("__MACOSX/") || !path.toLowerCase(Locale.ROOT).endsWith(".arc")) continue;
                String[] parts = path.split("/");
                String name = parts[parts.length - 1].toLowerCase(Locale.ROOT);
                // Only a known basename ever reaches the filesystem, never an archive path.
                if (path.startsWith("/") || path.contains("../") || path.contains(":") ||
                        !name.matches("[a-z0-9_-]+\\.arc") || !new File(originals, name).isFile()) {
                    throw new IOException("Arsip tidak dikenal: " + name);
                }
                if (keys.isEmpty()) {
                    int folder = parts.length - 2;
                    if (folder >= 0 && parts[folder].equalsIgnoreCase("data")) folder--;
                    if (folder >= 0 && !parts[folder].equals(".")) title = parts[folder];
                }
                File target = new File(data, name);
                if (target.exists()) throw new IOException("Ada beberapa versi " + name + " dalam satu ZIP");
                if (entry.getSize() < 16 || entry.getSize() > remaining || entry.getSize() > data.getUsableSpace())
                    throw new IOException("Ukuran arsip tidak valid atau ruang penyimpanan kurang");
                CRC32 crc = new CRC32();
                try (InputStream in = zip.getInputStream(entry)) {
                    long bytes = copy(in, target, entry.getSize(), crc);
                    if (bytes != entry.getSize() || crc.getValue() != entry.getCrc()) throw new IOException("ZIP rusak: " + name);
                    remaining -= bytes;
                }
                validate(target);
                keys.add(name + ":" + entry.getSize() + ":" + crc.getValue());
            }
            if (keys.isEmpty()) throw new IOException("ZIP tidak berisi arsip .arc SH3");
            keys.sort(null);
            String id = UUID.nameUUIDFromBytes(String.join(";", keys).getBytes(StandardCharsets.UTF_8)).toString().replace("-", "");
            File dest = new File(packs, id);
            if (dest.exists()) throw new IOException("Paket ini sudah diimpor");
            title = title.replace('_', ' ').replaceAll("\\s+", " ").trim();
            if (title.isEmpty()) title = "Mod SH3";
            title = title.substring(0, Math.min(96, title.length()));
            Files.write(new File(staging, "name.txt").toPath(), title.getBytes(StandardCharsets.UTF_8));
            Files.move(staging.toPath(), dest.toPath(), StandardCopyOption.ATOMIC_MOVE);
            complete = true;
            return title;
        } finally {
            if (!complete) removeTree(staging);
        }
    }
}
