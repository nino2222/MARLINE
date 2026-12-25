package msbc;

import Others.DuEvaluateModel;
import Others.MultiSourceInstance;
import moa.classifiers.Classifier;
import moa.core.DoubleVector;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/** Replay a complete labelled stream, predicting each target before learning from it. */
public final class Runner {
    record Run(int seed, double[] accuracy, double[] sourcePlus, int correct, int empty,
               long guarded, int sourceChanges, int targetChanges) {
        double mean() { return Arrays.stream(accuracy).average().orElseThrow(); }
    }

    static Run evaluate(Settings s, Streams streams, int seed) {
        int target = s.sources().size();
        MSBC model = new MSBC();
        model.baseLearnerOption.setValueViaCLIString(s.learner() + " -l trees.HoeffdingTree -s " + s.size());
        ((Classifier) model.baseLearnerOption.getPreMaterializedObject()).setRandomSeed(seed);
        model.driftDetectionMethodOption.setValueViaCLIString(s.detector());
        model.forgettingFactor.setValue(s.theta());
        model.accuracyOption.setValue(s.sigma());
        model.targetDomainIndexOption.setValue(target);
        model.prepareForUse();
        model.resetLearning();

        for (int i = 0; i < target; i++) {
            for (var row : streams.get(s.sources().get(i)))
                model.trainOnInstance(new MultiSourceInstance(i, row));
        }
        int sourceChanges = model.changeDetected;
        var rows = streams.get(s.target());
        int n = rows.size(), window = s.windowFor(n);
        DuEvaluateModel scores = new DuEvaluateModel();
        scores.evaluateInitialize(s.segmentFor(n), window > 0, window);
        double[] sourcePlus = new double[n];
        int correct = 0, empty = 0;
        for (int t = 0; t < n; t++) {
            var sample = new MultiSourceInstance(target, rows.get(t));
            var query = new MultiSourceInstance(target, sample);
            query.setMissing(query.classIndex());
            var votes = new DoubleVector(model.getVotesForInstance(query));
            if (votes.numValues() == 0) empty++;
            for (double v : votes.getArrayRef()) {
                if (!Double.isFinite(v)) throw new IllegalStateException("Invalid vote at row " + (t + 1));
            }
            if (votes.maxIndex() == sample.classValue()) correct++;
            sourcePlus[t] = model.getWeightR();
            scores.evaluation(sample, votes);
            model.trainOnInstance(sample);
        }
        if (model.noEligibleVotes + model.noUsableVotes != empty)
            throw new IllegalStateException("Vote count mismatch.");
        long guarded = 0;
        for (var learners : model.ensemble.values())
            for (BaseLearner learner : learners) guarded += learner.guardedUpdates;
        double[] accuracy = scores.getResults().stream().mapToDouble(Double::doubleValue).toArray();
        return new Run(seed, accuracy, sourcePlus, correct, empty, guarded, sourceChanges,
                model.changeDetected - sourceChanges);
    }

    static Path output(Path dir) throws IOException {
        if (dir == null) return Files.createTempDirectory(Files.createDirectories(Path.of("results")), "run-");
        if (dir.getParent() != null) Files.createDirectories(dir.getParent());
        try {
            return Files.createDirectory(dir);
        } catch (FileAlreadyExistsException e) {
            throw new IOException(dir + " already exists. Choose a new --out directory.");
        }
    }

    private static void row(BufferedWriter file, Object... fields) throws IOException {
        StringJoiner line = new StringJoiner(",");
        for (Object field : fields) {
            String value = field.toString();
            if (value.contains(",") || value.contains("\"") || value.contains("\n") || value.contains("\r"))
                value = "\"" + value.replace("\"", "\"\"") + "\"";
            line.add(value);
        }
        file.write(line.toString());
        file.newLine();
    }

    private static void run(Settings.Plan plan) throws Exception {
        Streams streams = new Streams(plan.settings());
        Path dir = output(plan.out());
        System.out.println("Output: " + dir);
        try (var summary = Files.newBufferedWriter(dir.resolve("summary.csv"));
             var runs = Files.newBufferedWriter(dir.resolve("runs.csv"));
             var curve = Files.newBufferedWriter(dir.resolve("curve.csv"));
             var pool = Executors.newFixedThreadPool(plan.jobs())) {
            row(summary, "id", "target", "mode", "sources", "learner", "detector", "size", "theta",
                    "sigma", "metric", "length", "n", "first_seed", "runs", "mean_accuracy", "time_sd",
                    "fraction_correct", "empty_votes", "guarded_updates");
            row(runs, "id", "seed", "n", "mean_accuracy", "fraction_correct", "empty_votes",
                    "guarded_updates", "source_changes", "target_changes");
            row(curve, "id", "step", "mean_accuracy", "mean_source_plus_weight");
            for (Settings s : plan.settings()) {
                int n = streams.get(s.target()).size();
                int window = s.windowFor(n);
                double[] acc = new double[n], weight = new double[n];
                long correct = 0, empty = 0, guarded = 0;
                System.out.printf("Running %s  %s  (%d seed%s)%n", s.id(), s.target().getFileName(),
                        plan.runs(), plan.runs() == 1 ? "" : "s");
                // Bound the number of live models and curves. Reduce in seed order for reproducibility.
                Deque<Future<Run>> queue = new ArrayDeque<>();
                for (int i = 0; i < plan.runs(); i++) {
                    int seed = plan.seed() + i;
                    queue.add(pool.submit(() -> evaluate(s, streams, seed)));
                    while (queue.size() >= plan.jobs() || (i == plan.runs() - 1 && !queue.isEmpty())) {
                        Run r = queue.remove().get();
                        row(runs, s.id(), r.seed(), n, r.mean(), (double) r.correct() / n, r.empty(),
                                r.guarded(), r.sourceChanges(), r.targetChanges());
                        correct += r.correct();
                        empty += r.empty();
                        guarded += r.guarded();
                        for (int t = 0; t < n; t++) {
                            acc[t] += r.accuracy()[t];
                            weight[t] += r.sourcePlus()[t];
                        }
                    }
                }
                for (int t = 0; t < n; t++) {
                    acc[t] /= plan.runs();
                    row(curve, s.id(), t + 1, acc[t], weight[t] / plan.runs());
                }
                double mean = Arrays.stream(acc).average().orElseThrow();
                double ss = 0;
                for (double x : acc) ss += (x - mean) * (x - mean);
                double sd = n == 1 ? 0 : Math.sqrt(ss / (n - 1));
                double fraction = (double) correct / n / plan.runs();
                String sources = String.join(" | ", s.sources().stream().map(Path::toString).toList());
                row(summary, s.id(), s.target(), s.mode(), sources, s.learner(), s.detector(), s.size(),
                        s.theta(), s.sigma(), window > 0 ? "window" : "segment",
                        window > 0 ? window : s.segmentFor(n), n, plan.seed(), plan.runs(), mean, sd,
                        fraction, empty, guarded);
                summary.flush();
                runs.flush();
                curve.flush();
                System.out.printf(Locale.ROOT, "  Mean accuracy %.6f  |  Fraction correct %.6f  |  Empty votes %d%n",
                        mean, fraction, empty);
            }
        }
        System.out.println("Saved " + dir.resolve("summary.csv") + ", runs.csv and curve.csv");
    }

    public static void main(String[] args) {
        try {
            run(Settings.parse(args));
        } catch (Exception e) {
            Throwable error = e instanceof ExecutionException ? e.getCause() : e;
            String detail = error.getMessage() == null ? error.toString() : error.getMessage();
            System.err.println("MARLINE: " + detail + "\nFor usage, run java Marline.java help");
            System.exit(1);
        }
    }
}
