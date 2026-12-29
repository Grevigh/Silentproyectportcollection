package com.shcollection.port;

import java.io.*;
import java.util.Arrays;

// Henry's Xbox shirt uses a Morton-ordered P8 surface and a BGRA palette.
// Split the widest RGB range until each box is flat or the palette is full.
final class StudioClothing {
    static void writeShirt(int[] pixels,int height,OutputStream out) throws IOException {
        if ((height!=128 && height!=256) || pixels.length!=256*height) throw new IOException();
        int[] order=new int[pixels.length], start=new int[256], end=new int[256];
        long[] sorted=new long[pixels.length];
        for (int i=0;i<order.length;i++) order[i]=i;
        end[0]=pixels.length;
        int boxes=1;
        // Breadth-first subdivision keeps very detailed regions from using
        // all the colours before the other half of the image is processed.
        for (int before=0;before<boxes && boxes<256;) {
            before=boxes;
            for (int box=0;box<before && boxes<256;box++) {
                int lo=start[box],hi=end[box],axis=0,span=0;
                for (int shift=0;shift<=16;shift+=8) {
                    int min=255,max=0;
                    for (int i=lo;i<hi;i++) {
                        int c=(pixels[order[i]]>>>shift)&255;
                        min=Math.min(min,c); max=Math.max(max,c);
                    }
                    if (max-min>span) { span=max-min; axis=shift; }
                }
                if (span==0) continue;
                for (int i=lo;i<hi;i++) sorted[i]=((long)((pixels[order[i]]>>>axis)&255)<<32)|order[i];
                Arrays.sort(sorted,lo,hi);
                int mid=(lo+hi)/2,left=mid,right=mid;
                while (left>lo && sorted[left-1]>>>32==sorted[mid]>>>32) left--;
                while (right<hi && sorted[right]>>>32==sorted[mid]>>>32) right++;
                int cut=left==lo || (right<hi && right-mid<mid-left)?right:left;
                for (int i=lo;i<hi;i++) order[i]=(int)sorted[i];
                end[box]=start[boxes]=cut; end[boxes++]=hi;
            }
        }
        byte[] indices=new byte[pixels.length],palette=new byte[1024];
        for (int box=0;box<boxes;box++) {
            int b=0,g=0,r=0,count=end[box]-start[box];
            for (int i=start[box];i<end[box];i++) {
                int p=order[i],c=pixels[p];
                b+=c&255; g+=(c>>>8)&255; r+=(c>>>16)&255;
                int address=0;
                for (int k=0;k<8;k++) address|=((p>>>k)&1)<<(2*k) | ((p>>>(8+k))&1)<<(2*k+1);
                indices[address]=(byte)box;
            }
            palette[box*4]=(byte)(b/count); palette[box*4+1]=(byte)(g/count);
            palette[box*4+2]=(byte)(r/count); palette[box*4+3]=(byte)255;
        }
        out.write(indices); out.write(palette);
    }
}
