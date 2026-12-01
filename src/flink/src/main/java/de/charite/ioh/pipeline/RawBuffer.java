package de.charite.ioh.pipeline;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;

/**
 * Per-case keyed state in raw mode: the recent records of each forwarded label,
 * one copy each. A sliding window would hold one copy per overlapping window
 * (60 for a 30 min window sliding every 30 s), which for 500 Hz ECG is
 * hundreds of MB per case.
 *
 * <p>At a grid time T the model gets, per label, every record with
 * {@code tFirstMs <= T} that still reaches into {@code (T - lookback, T]}.
 * After emitting, records that can no longer reach a later grid time are
 * dropped.
 */
public class RawBuffer {
    public HashMap<String, ArrayList<RawPacket>> byLabel = new HashMap<>();
    public long firstEventMs = Long.MAX_VALUE;
    public long lastFiredMs = Long.MIN_VALUE;
    /**
     * Timing of every record of the case, forwarded or not, by the grid time it
     * completes: {oldest event, newest event, oldest append, newest append, count}.
     * A grid time fires for every case that is sending anything, and its latency
     * fields describe the records that arrived for it, whatever the model reads.
     */
    public HashMap<Long, long[]> pending = new HashMap<>();

    public RawBuffer() {}

    public void note(long gridMs, long eventFirstMs, long eventLastMs, long appendMs) {
        long[] a = pending.computeIfAbsent(gridMs,
                k -> new long[] {Long.MAX_VALUE, Long.MIN_VALUE, Long.MAX_VALUE, Long.MIN_VALUE, 0});
        a[0] = Math.min(a[0], eventFirstMs);
        a[1] = Math.max(a[1], eventLastMs);
        a[2] = Math.min(a[2], appendMs);
        a[3] = Math.max(a[3], appendMs);
        a[4]++;
    }

    /** Fold and drop the timing of every grid time up to {@code t}. */
    public long[] takePending(long t) {
        long[] r = {Long.MAX_VALUE, Long.MIN_VALUE, Long.MAX_VALUE, Long.MIN_VALUE, 0};
        pending.entrySet().removeIf(e -> {
            if (e.getKey() > t) return false;
            long[] a = e.getValue();
            r[0] = Math.min(r[0], a[0]);
            r[1] = Math.max(r[1], a[1]);
            r[2] = Math.min(r[2], a[2]);
            r[3] = Math.max(r[3], a[3]);
            r[4] += a[4];
            return true;
        });
        return r;
    }

    public void add(String label, RawPacket p) {
        byLabel.computeIfAbsent(label, k -> new ArrayList<>()).add(p);
        firstEventMs = Math.min(firstEventMs, p.tFirstMs);
    }

    /** Records for grid time {@code t}, per label, each list sorted by first event time. */
    public HashMap<String, ArrayList<RawPacket>> collect(long t, Map<String, Long> lookbackMs) {
        HashMap<String, ArrayList<RawPacket>> out = new HashMap<>();
        byLabel.forEach((label, list) -> {
            Long lb = lookbackMs.get(label);
            if (lb == null) return;
            ArrayList<RawPacket> sel = new ArrayList<>();
            for (RawPacket p : list) {
                if (p.tFirstMs <= t && p.tLastMs > t - lb) sel.add(p);
            }
            sel.sort((a, b) -> Long.compare(a.tFirstMs, b.tFirstMs));
            if (!sel.isEmpty()) out.put(label, sel);
        });
        return out;
    }

    /** Drop records that cannot reach any grid time after {@code t}. */
    public void trim(long t, Map<String, Long> lookbackMs, long slideMs) {
        byLabel.forEach((label, list) -> {
            long lb = lookbackMs.getOrDefault(label, 0L);
            list.removeIf(p -> p.tLastMs <= t + slideMs - lb);
        });
    }

    public long size() {
        long n = 0;
        for (ArrayList<RawPacket> l : byLabel.values()) n += l.size();
        return n;
    }
}
