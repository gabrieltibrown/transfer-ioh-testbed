package de.charite.ioh.pipeline;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import org.apache.flink.api.common.functions.OpenContext;
import org.apache.flink.streaming.api.functions.async.ResultFuture;
import org.apache.flink.streaming.api.functions.async.RichAsyncFunction;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Collections;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Calls the inference service without blocking the operator. The number of
 * in-flight requests per subtask is bounded by the capacity given to
 * {@code AsyncDataStream.unorderedWait}; when the service is slower than demand
 * the operator fills to capacity and back-pressures the source. Timeouts and
 * errors become predictions with a non-ok status so the run completes and the
 * failure is counted at the interface.
 */
public class InferenceAsyncFunction extends RichAsyncFunction<FeatureVector, Prediction> {
    private static final long serialVersionUID = 1L;

    private final String url;
    private final long timeoutMs;
    private transient HttpClient client;
    private transient ObjectMapper mapper;
    /** In-flight requests, so an operator timeout cancels the HTTP call instead of leaving it queued at the service. */
    private transient Map<FeatureVector, CompletableFuture<?>> inFlight;

    public InferenceAsyncFunction(String url, long timeoutMs) {
        this.url = url;
        this.timeoutMs = timeoutMs;
    }

    @Override
    public void open(OpenContext openContext) {
        client = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).connectTimeout(Duration.ofMillis(timeoutMs)).build();
        mapper = new ObjectMapper();
        inFlight = new ConcurrentHashMap<>();
    }

    @Override
    public void asyncInvoke(FeatureVector fv, ResultFuture<Prediction> result) throws Exception {
        ObjectNode body = mapper.createObjectNode();
        body.put("caseId", fv.caseId);
        body.put("windowEndMs", fv.windowEndMs);
        ObjectNode feats = body.putObject("features");
        fv.features.forEach((label, s) -> {
            ObjectNode f = feats.putObject(label);
            f.put("mean", s.mean());
            f.put("min", s.min);
            f.put("max", s.max);
            f.put("last", s.last);
            f.put("count", s.count);
        });
        if (fv.series != null) {
            ObjectNode series = body.putObject("series");
            fv.series.forEach((label, packets) -> {
                ObjectNode sn = series.putObject(label);
                if (!packets.isEmpty() && packets.get(0).wave) {
                    com.fasterxml.jackson.databind.node.ArrayNode arr = sn.putArray("packets");
                    for (RawPacket p : packets) {
                        ObjectNode pn = arr.addObject();
                        pn.put("t0Ms", p.tFirstMs);
                        pn.put("hz", p.hz);
                        com.fasterxml.jackson.databind.node.ArrayNode v = pn.putArray("v");
                        for (double x : p.v) {
                            if (Double.isFinite(x)) v.add(x); else v.addNull();
                        }
                    }
                } else {
                    com.fasterxml.jackson.databind.node.ArrayNode t = sn.putArray("tMs");
                    com.fasterxml.jackson.databind.node.ArrayNode v = sn.putArray("v");
                    for (RawPacket p : packets) {
                        t.add(p.tFirstMs);
                        if (Double.isFinite(p.v[0])) v.add(p.v[0]); else v.addNull();
                    }
                }
            });
        }
        final byte[] payload = mapper.writeValueAsBytes(body);
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofMillis(timeoutMs))
                .header("content-type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofByteArray(payload))
                .build();
        final long tSent = System.currentTimeMillis();
        final int subtask = getRuntimeContext().getTaskInfo().getIndexOfThisSubtask();
        CompletableFuture<HttpResponse<String>> future = client.sendAsync(req, HttpResponse.BodyHandlers.ofString());
        inFlight.put(fv, future);
        future.whenComplete((resp, err) -> {
            inFlight.remove(fv);
            if (err instanceof java.util.concurrent.CancellationException) {
                return; // timed out at the operator; timeout() already completed the result
            }
            Prediction p = new Prediction();
            p.window = fv;
            p.tInferenceSentMs = tSent;
            p.tInferenceReturnedMs = System.currentTimeMillis();
            p.subtask = subtask;
            p.requestBytes = payload.length;
            if (err != null) {
                p.status = err.getClass().getSimpleName().contains("Timeout") ? "timeout" : "error";
                p.error = err.toString();
            } else {
                p.httpStatus = resp.statusCode();
                try {
                    JsonNode n = mapper.readTree(resp.body());
                    p.stub = n;
                    if (resp.statusCode() == 200) {
                        p.status = "ok";
                        p.risk = n.path("risk").asDouble(Double.NaN);
                    } else if (resp.statusCode() == 503) {
                        p.status = "rejected";
                    } else {
                        p.status = "error";
                        p.error = "http " + resp.statusCode();
                    }
                } catch (Exception e) {
                    p.status = "error";
                    p.error = e.toString();
                }
            }
            result.complete(Collections.singleton(p));
        });
    }

    @Override
    public void timeout(FeatureVector fv, ResultFuture<Prediction> result) {
        CompletableFuture<?> f = inFlight.remove(fv);
        if (f != null) {
            f.cancel(true);
        }
        Prediction p = new Prediction();
        p.window = fv;
        p.status = "timeout";
        p.error = "async operator timeout after " + timeoutMs + " ms";
        p.tInferenceReturnedMs = System.currentTimeMillis();
        result.complete(Collections.singleton(p));
    }
}
