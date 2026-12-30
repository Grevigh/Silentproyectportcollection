package com.shcollection.port;

import java.io.BufferedReader;
import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.InterruptedIOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.IntConsumer;

/** Offline comparison of XDVDFS game files, independent of sector order and disc padding. */
final class IsoVerifier {
    private static final int SECTOR = 2048;
    private static final String MAGIC = "MICROSOFT*XBOX*MEDIA";
    private final RandomAccessFile image;
    private final long length;
    private final Map<String, Entry> reference = new LinkedHashMap<>();
    private final Set<String> paths = new HashSet<>();
    private long base, total;
    private int tableBudget = 8 << 20;
    private int extra;

    private static final class Entry {
        final String path, hash;
        final long size;
        long offset = -1, actualSize;

        Entry(String path, String hash, long size) {
            this.path = path;
            this.hash = hash;
            this.size = size;
        }
    }

    private IsoVerifier(RandomAccessFile image, InputStream manifest) throws IOException {
        this.image = image;
        length = image.length();
        // Each line: SHA-256, byte count, lowercase path. Empty placeholders carry no payload.
        BufferedReader reader = new BufferedReader(new InputStreamReader(manifest, StandardCharsets.UTF_8));
        try {
            for (String line; (line = reader.readLine()) != null; ) {
                String[] fields = line.split(" ", 3);
                if (fields.length != 3 || fields[0].length() != 64) throw new IOException("Acuan ISO tidak valid");
                Entry e = new Entry(fields[2], fields[0], Long.parseLong(fields[1]));
                if (e.size <= 0 || reference.put(e.path, e) != null) throw new IOException("Acuan ISO tidak valid");
                total += e.size;
            }
        } catch (NumberFormatException ex) {
            throw new IOException("Ukuran file acuan tidak valid", ex);
        }
        if (!reference.containsKey("default.xbe")) throw new IOException("Acuan ISO tidak lengkap");
    }

    static String check(File file, InputStream manifest, IntConsumer progress) throws IOException {
        try (RandomAccessFile image = new RandomAccessFile(file, "r")) {
            IsoVerifier scan = new IsoVerifier(image, manifest);
            scan.index();
            return scan.compare(progress);
        } catch (EOFException e) {
            throw new IOException("Pembacaan berhenti sebelum akhir data ISO.", e);
        }
    }

    private static void checkCancelled() throws InterruptedIOException {
        if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException("Dibatalkan");
    }

    private static long uint(ByteBuffer data, int at) {
        return Integer.toUnsignedLong(data.getInt(at));
    }

    private void index() throws IOException {
        // Same two layouts as sdk/runtime/kernel/disc.cpp: XISO and full Xbox disc.
        byte[] volume = new byte[SECTOR];
        for (long partition : new long[] {0, 0x18300000L}) {
            long pos = partition + 32L * SECTOR;
            if (pos + SECTOR > length) continue;
            image.seek(pos);
            image.readFully(volume);
            if (!MAGIC.equals(new String(volume, 0, 20, StandardCharsets.US_ASCII)) ||
                    !MAGIC.equals(new String(volume, 0x7ec, 20, StandardCharsets.US_ASCII))) continue;
            base = partition;
            ByteBuffer header = ByteBuffer.wrap(volume).order(ByteOrder.LITTLE_ENDIAN);
            directory("", base + uint(header, 20) * SECTOR, uint(header, 24), 0);
            return;
        }
        throw new IOException("Header Xbox tidak ditemukan. Format tidak didukung atau ISO tidak lengkap.");
    }

    private void checkRange(String name, long offset, long size) throws IOException {
        if (size > 0 && offset + size > length) {
            throw new IOException("Data melewati akhir ISO: " + name + ". ISO terpotong atau tabel file rusak.");
        }
    }

    private void directory(String prefix, long offset, long size, int depth) throws IOException {
        checkCancelled();
        checkRange(prefix.isEmpty() ? "/" : prefix, offset, size);
        if (size == 0) return;
        // Bound work and memory even when a broken table points back to a parent.
        if (depth > 16 || size > tableBudget) throw new IOException("Tabel folder di luar batas: " + prefix);
        tableBudget -= (int) size;
        byte[] bytes = new byte[(int) size];
        image.seek(offset);
        image.readFully(bytes);
        ByteBuffer table = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        ArrayDeque<Integer> pending = new ArrayDeque<>();
        BitSet seen = new BitSet();
        pending.push(0);
        while (!pending.isEmpty()) {
            checkCancelled();
            int at = pending.pop();
            if (at + 14 > size || seen.get(at / 4)) throw new IOException("Tabel folder tidak valid: /" + prefix);
            seen.set(at / 4);
            int left = table.getShort(at) & 0xffff, right = table.getShort(at + 2) & 0xffff;
            if (left == 0xffff) continue;
            if (left != 0) pending.push(left * 4);
            if (right != 0) pending.push(right * 4);
            int n = bytes[at + 13] & 255;
            if (n == 0 || at + 14 + n > size || prefix.length() + n > 512 || paths.size() >= 50000)
                throw new IOException("Entri folder tidak valid: /" + prefix);
            String name = new String(bytes, at + 14, n, StandardCharsets.ISO_8859_1).toLowerCase(Locale.ROOT);
            String path = prefix + name;
            if (name.contains("/") || name.contains("\\") || !paths.add(path))
                throw new IOException("Nama tidak valid atau ganda: " + path);
            long start = base + uint(table, at + 4) * SECTOR, count = uint(table, at + 8);
            checkRange(path, start, count);
            if ((bytes[at + 12] & 0x10) != 0) {
                directory(path + "/", start, count, depth + 1);
            } else {
                Entry e = reference.get(path);
                if (e != null) {
                    e.offset = start;
                    e.actualSize = count;
                } else if (count > 0) extra++;
            }
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder result = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) result.append(Character.forDigit((b >> 4) & 15, 16)).append(Character.forDigit(b & 15, 16));
        return result.toString();
    }

    private String compare(IntConsumer progress) throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException ex) {
            throw new IOException("SHA-256 tidak tersedia", ex);
        }
        ArrayList<Entry> files = new ArrayList<>(reference.values());
        files.sort(Comparator.comparingLong(e -> e.offset)); // Sequential reads on phone storage.
        byte[] buffer = new byte[512 * 1024];
        long done = 0;
        int missing = 0, changed = 0, percent = 0;
        StringBuilder details = new StringBuilder();
        for (Entry e : files) {
            checkCancelled();
            String problem = null;
            if (e.offset < 0) {
                missing++;
                problem = "Hilang";
            } else if (e.actualSize != e.size) {
                changed++;
                problem = "Ukuran berbeda";
            } else {
                try {
                    image.seek(e.offset);
                    for (long left = e.size; left > 0; ) {
                        checkCancelled();
                        int n = (int) Math.min(left, buffer.length);
                        image.readFully(buffer, 0, n);
                        digest.update(buffer, 0, n);
                        left -= n;
                        int current = (int) ((done + e.size - left) * 100 / total);
                        if (current > percent) progress.accept(percent = current);
                    }
                } catch (IOException ex) {
                    checkCancelled();
                    throw new IOException("Gagal membaca " + e.path + ": " + ex.getMessage(), ex);
                }
                if (!e.hash.equals(hex(digest.digest()))) {
                    changed++;
                    problem = "Isi berbeda";
                }
            }
            done += e.size;
            if (problem != null && missing + changed <= 6) details.append("\n").append(problem).append(": ").append(e.path);
        }
        if (image.length() != length) throw new IOException("Ukuran ISO berubah saat diperiksa. Coba lagi.");
        if (percent < 100) progress.accept(100);
        String summary = (files.size() - missing - changed) + "/" + files.size() + " file acuan cocok (SHA-256).";
        if (extra > 0) summary += "\n" + extra + " file tambahan di luar acuan.";
        if (missing + changed == 0) return summary;
        return summary + "\nHilang: " + missing + " · Berbeda: " + changed + "\n" + details
                + "\n\nCek versi game, mod, atau salinan ISO. Perbedaan isi belum tentu berarti rusak.";
    }
}
