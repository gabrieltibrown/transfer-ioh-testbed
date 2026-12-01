package de.charite.ioh.pipeline;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RawBufferTest {
    private static RawPacket num(long t, double v) {
        RawPacket p = new RawPacket();
        p.tFirstMs = p.tLastMs = t;
        p.tAppendMs = t + 5;
        p.v = new double[] {v};
        return p;
    }

    private static RawPacket wave(long tFirst, long tLast) {
        RawPacket p = new RawPacket();
        p.tFirstMs = tFirst;
        p.tLastMs = tLast;
        p.wave = true;
        p.hz = 500;
        p.v = new double[] {1, Double.NaN, 3};
        return p;
    }

    @Test
    void collectsRecordsReachingIntoTheLookback() {
        LinkedHashMap<String, Long> lb = new LinkedHashMap<>();
        lb.put("HR", 10_000L);
        lb.put("ECG_II", 60_000L);
        RawBuffer b = new RawBuffer();
        for (long t = 0; t <= 40_000; t += 2_000) b.add("HR", num(t, t / 1000.0));
        b.add("ECG_II", wave(0, 9_998));
        b.add("ECG_II", wave(10_000, 19_998));
        b.add("ECG_II", wave(20_000, 29_998));
        b.add("ECG_II", wave(30_002, 40_000));   // first sample after t = 30000: not yet
        b.add("OTHER", num(1_000, 1));
        HashMap<String, ArrayList<RawPacket>> out = b.collect(30_000, lb);
        // HR in (20000, 30000]
        assertEquals(5, out.get("HR").size());
        assertEquals(22_000, out.get("HR").get(0).tFirstMs);
        assertEquals(30_000, out.get("HR").get(4).tFirstMs);
        // ECG packets with first sample <= 30000 that reach past -30000
        assertEquals(3, out.get("ECG_II").size());
        assertFalse(out.containsKey("OTHER"));
    }

    @Test
    void trimKeepsOnlyWhatTheNextGridTimeNeeds() {
        LinkedHashMap<String, Long> lb = new LinkedHashMap<>();
        lb.put("HR", 10_000L);
        RawBuffer b = new RawBuffer();
        for (long t = 0; t <= 40_000; t += 2_000) b.add("HR", num(t, 0));
        b.trim(30_000, lb, 30_000);
        // next grid time 60000 needs (50000, 60000]: nothing up to 40000 survives
        assertEquals(0, b.size());
        RawBuffer c = new RawBuffer();
        for (long t = 0; t <= 40_000; t += 2_000) c.add("HR", num(t, 0));
        c.trim(30_000, lb, 5_000);
        // next grid time 35000 needs (25000, 35000]
        assertEquals(26_000, c.byLabel.get("HR").get(0).tFirstMs);
    }

    @Test
    void pendingTimingFoldsEveryGridTimeUpToT() {
        RawBuffer b = new RawBuffer();
        b.note(30_000, 25_000, 29_000, 29_010);
        b.note(30_000, 28_000, 30_000, 30_020);
        b.note(60_000, 45_000, 59_000, 59_030);
        long[] r = b.takePending(30_000);
        assertEquals(25_000, r[0]);
        assertEquals(30_000, r[1]);
        assertEquals(30_020, r[3]);
        assertEquals(2, r[4]);
        assertEquals(1, b.pending.size());
    }

    @Test
    void gridTimesAreMultiplesOfTheSlide() {
        assertEquals(30_000, RawSeriesFunction.gridAtOrAfter(30_000, 30_000));
        assertEquals(60_000, RawSeriesFunction.gridAtOrAfter(30_001, 30_000));
        assertEquals(0, RawSeriesFunction.gridAtOrAfter(-29_999, 30_000));
    }

    @Test
    void rawSpecParses() {
        LinkedHashMap<String, Long> m = JobConfig.parseRaw("HR:600000, ECG_II:60000");
        assertEquals(600_000L, m.get("HR"));
        assertEquals(60_000L, m.get("ECG_II"));
        assertTrue(JobConfig.parseRaw("").isEmpty());
        assertThrows(IllegalArgumentException.class, () -> JobConfig.parseRaw("HR"));
    }

    @Test
    void wavePacketsKeepPhysicalValuesAndMarkGaps() {
        Measurement m = new Measurement();
        m.kind = Measurement.WAVE;
        m.label = "ECG_II";
        m.samples = new int[] {0, 10, 20, 30};
        m.invalidIdx = new int[] {1};
        m.unavailableIdx = new int[] {3};
        m.scaleLower = 0;
        m.scaleUpper = 100;
        m.calibrationLower = 0;
        m.calibrationUpper = 50;
        m.hz = 500;
        RawPacket p = RawPacket.of(m);
        assertEquals(0.0, p.v[0]);
        assertTrue(Double.isNaN(p.v[1]));
        assertEquals(10.0, p.v[2]);
        assertTrue(Double.isNaN(p.v[3]));
    }
}
