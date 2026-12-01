package de.charite.ioh.pipeline;

import org.apache.flink.api.common.functions.OpenContext;
import org.apache.flink.api.common.state.ValueState;
import org.apache.flink.api.common.state.ValueStateDescriptor;
import org.apache.flink.streaming.api.functions.KeyedProcessFunction;
import org.apache.flink.util.Collector;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;

/**
 * Raw mode: instead of aggregating a sliding window, keep the recent raw
 * records of the labels the model asks for and hand them over every slide.
 * Grid times are multiples of the slide in event time, fired by event-time
 * timers, so a grid time fires once the watermark has passed it, as a window
 * end would. Every record of the case schedules its grid time, so a case gets
 * a prediction every slide while it is sending anything, whatever labels the
 * model reads. The latency fields describe the records that completed the grid
 * interval, not the (possibly older) records the model reads: a cuff reading
 * minutes old does not make the pipeline minutes slow.
 */
public class RawSeriesFunction extends KeyedProcessFunction<String, Measurement, FeatureVector> {
    private static final long serialVersionUID = 1L;

    private final LinkedHashMap<String, Long> lookbackMs;
    private final long slideMs;
    private final long maxLookbackMs;
    private transient ValueState<RawBuffer> state;

    public RawSeriesFunction(LinkedHashMap<String, Long> lookbackMs, long slideMs) {
        this.lookbackMs = lookbackMs;
        this.slideMs = slideMs;
        this.maxLookbackMs = lookbackMs.values().stream().mapToLong(Long::longValue).max().orElse(0L);
    }

    @Override
    public void open(OpenContext ctx) {
        state = getRuntimeContext().getState(new ValueStateDescriptor<>("raw", RawBuffer.class));
    }

    /** First grid time at or after {@code t}. */
    static long gridAtOrAfter(long t, long slideMs) {
        return Math.floorDiv(t + slideMs - 1, slideMs) * slideMs;
    }

    @Override
    public void processElement(Measurement m, Context ctx, Collector<FeatureVector> out) throws Exception {
        RawBuffer b = state.value();
        if (b == null) {
            b = new RawBuffer();
        }
        long t = gridAtOrAfter(m.eventTimeMs, slideMs);
        if (t > b.lastFiredMs) {
            b.note(t, m.eventTimeFirstMs, m.eventTimeMs, m.tAppendMs);
            ctx.timerService().registerEventTimeTimer(t);
        }
        if (lookbackMs.containsKey(m.label)) {
            b.add(m.label, RawPacket.of(m));
        }
        state.update(b);
    }

    @Override
    public void onTimer(long t, OnTimerContext ctx, Collector<FeatureVector> out) throws Exception {
        RawBuffer b = state.value();
        if (b == null || t <= b.lastFiredMs) {
            return;
        }
        HashMap<String, ArrayList<RawPacket>> series = b.collect(t, lookbackMs);
        FeatureVector fv = new FeatureVector();
        fv.caseId = ctx.getCurrentKey();
        fv.windowStartMs = t - maxLookbackMs;
        fv.windowEndMs = t;
        fv.partial = fv.windowStartMs < b.firstEventMs;
        fv.watermarkAtFireMs = ctx.timerService().currentWatermark();
        fv.tWindowFiredMs = System.currentTimeMillis();
        // Latency fields: the records that completed this grid interval (all labels),
        // so T_pipeline means the same for every model. Counts: what the model gets.
        long[] timing = b.takePending(t);
        fv.tEventOldestMs = timing[0];
        fv.tEventNewestMs = timing[1];
        fv.tAppendOldestMs = timing[2];
        fv.tAppendNewestMs = timing[3];
        fv.appendTimeAuthoritative = true;
        for (ArrayList<RawPacket> list : series.values()) {
            for (RawPacket p : list) {
                fv.nRecords++;
                if (p.wave) fv.nWave++; else fv.nNumeric++;
                fv.appendTimeAuthoritative &= p.appendTimeAuthoritative;
            }
        }
        fv.series = series;
        fv.subtask = getRuntimeContext().getTaskInfo().getIndexOfThisSubtask();
        b.lastFiredMs = t;
        b.trim(t, lookbackMs, slideMs);
        state.update(b);
        if (timing[4] > 0) {
            out.collect(fv);
        }
    }
}
