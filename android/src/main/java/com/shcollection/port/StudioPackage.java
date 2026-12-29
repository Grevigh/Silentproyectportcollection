package com.shcollection.port;

import java.io.*;
import java.util.Locale;
import java.util.zip.*;

// Never extract archive paths. Copy just one GLB to an app-owned temp file.
final class StudioPackage {
    private static final int LIMIT=48*1024*1024;

    static void unpack(InputStream source,OutputStream target) throws IOException {
        BufferedInputStream in=new BufferedInputStream(source);
        in.mark(4);
        boolean zip=in.read()=='P' && in.read()=='K';
        in.reset();
        if (!zip) { copy(in,target,LIMIT); return; }
        try (ZipInputStream archive=new ZipInputStream(in)) {
            int remaining=LIMIT, entries=0;
            boolean found=false;
            for (ZipEntry e;(e=archive.getNextEntry())!=null;) {
                if (++entries>64 || e.getSize()>remaining) throw new IOException("Archive exceeds limit");
                String name=e.getName().toLowerCase(Locale.ROOT);
                boolean model=!e.isDirectory() && (name.endsWith(".glb") || name.endsWith(".vrm"));
                if (model && found) throw new IOException("Select a ZIP with one model");
                remaining-=copy(archive,model?target:null,remaining);
                found|=model;
            }
            if (!found) throw new IOException("Missing GLB");
        }
    }

    static int copy(InputStream in,OutputStream out,int limit) throws IOException {
        byte[] buf=new byte[32768]; int total=0;
        for (int n;(n=in.read(buf))!=-1;) {
            if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
            if ((total+=n)>limit) throw new IOException("Limit: 48 MiB");
            if (out!=null) out.write(buf,0,n);
        }
        return total;
    }
}
