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

    public RawBuffer() {}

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
