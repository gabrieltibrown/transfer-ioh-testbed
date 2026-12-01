package de.charite.ioh.pipeline;

/**
 * One forwarded record in raw mode: a numeric (one value, {@code hz} 0) or a
 * wave packet (physical values, NaN where invalid or unavailable). Flink POJO.
 */
public class RawPacket {
    /** Event time of the first sample, or of the value. */
    public long tFirstMs;
    /** Event time of the last sample; equals tFirstMs for numerics. */
    public long tLastMs;
    public long tAppendMs;
    public boolean appendTimeAuthoritative;
    public double hz;
    public double[] v;
    public boolean wave;

    public RawPacket() {}

    public static RawPacket of(Measurement m) {
        RawPacket p = new RawPacket();
        p.tFirstMs = m.eventTimeFirstMs;
        p.tLastMs = m.eventTimeMs;
        p.tAppendMs = m.tAppendMs;
        p.appendTimeAuthoritative = m.appendTimeAuthoritative;
        p.wave = m.isWave();
        if (p.wave) {
            p.hz = m.hz;
            p.v = new double[m.samples.length];
            for (int i = 0; i < m.samples.length; i++) {
                p.v[i] = m.physical(m.samples[i]);
            }
            for (int i : m.invalidIdx) {
                if (i >= 0 && i < p.v.length) p.v[i] = Double.NaN;
            }
            for (int i : m.unavailableIdx) {
                if (i >= 0 && i < p.v.length) p.v[i] = Double.NaN;
            }
        } else {
            p.hz = 0;
            p.v = new double[] {m.value};
        }
        return p;
    }
}
