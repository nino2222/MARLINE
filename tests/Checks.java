package msbc;

import Others.DuEvaluateModel;
import Others.MSfileStream;
import moa.core.DoubleVector;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;

public final class Checks {
    private static final String HOLIDAY = "DataSets/Real/holiday.arff";
    private static final String DC = "DataSets/Real/DCweekday.arff";

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static void reject(String... args) throws IOException {
        try {
            Settings.parse(args);
            throw new AssertionError("Accepted invalid arguments " + Arrays.toString(args));
        } catch (IllegalArgumentException expected) {
            check(!expected.getMessage().isBlank(), "Missing error message");
        }
    }

    private static void options() throws IOException {
        check(Settings.parse().settings().getFirst().id().equals("122"), "Default setting");
        check(Settings.parse("run", "real").settings().size() == 24, "Real count");
        var bundled = Settings.parse("run", "bundled").settings();
        check(bundled.size() == 96, "Bundled count");
        for (var s : bundled) {
            check(Files.isRegularFile(s.target()), "Missing " + s.target());
            for (Path source : s.sources()) check(Files.isRegularFile(source), "Missing " + source);
        }
        var all = Settings.parse("run", "all", "--non-similar", "extra.arff").settings();
        check(all.size() == 132 && all.get(36).sources().equals(List.of(Path.of("extra.arff"))), "Extra input");
        check(all.get(108 - 1).sources().size() == 6, "E2i sources");
        check(all.get(130 - 1).sources().getFirst().endsWith("DCweekend.arff"), "Weekday source");
        reject("run", "37");
        reject("run", "all");
        reject("run", "0");
        reject("run", "133");
        reject("run", "1", "1");
        reject("run", "2", "--jobs", "0");
        reject("custom", "--target", HOLIDAY, "--theta", "NaN");
        reject("custom", "--target", HOLIDAY, "--segment", "2", "--window", "1");
        reject("custom", "--source", DC);
        try {
            Runner.output(Path.of("DataSets"));
            throw new AssertionError("Accepted an existing directory");
        } catch (IOException expected) {
            check(expected.getMessage().contains("already exists"), "Overwrite protection");
        }
        System.out.println("PASS  Settings, bundled files and output protection");
    }

    private static void scores() {
        var sample = new MSfileStream(HOLIDAY).nextInstance();
        sample.setClassValue(0);
        var eval = new DuEvaluateModel();
        var yes = new DoubleVector(new double[]{1, 0});
        var no = new DoubleVector(new double[]{0, 1});
        for (boolean sliding : new boolean[]{false, true}) {
            for (int k : new int[]{1, 2, 3, 38, 100, 497, 1206}) {
                eval.evaluateInitialize(k, sliding, k);
                try {
                    eval.getMeasurement();
                    throw new AssertionError("Accepted an empty curve");
                } catch (IllegalStateException expected) { }
                for (int t = 0; t < 2 * k + 4; t++) {
                    eval.evaluation(sample, t % 3 != 1 ? yes : no);
                    int start = sliding ? Math.max(0, t - k + 1) : t / k * k;
                    int hits = 0;
                    for (int i = start; i <= t; i++) if (i % 3 != 1) hits++;
                    check(eval.getResults().get(t) == (double) hits / (t + 1 - start), "Boundary at " + t);
                    if (t == 0) check(Arrays.equals(eval.getMeasurement(), new double[]{1, 0}), "First score");
                }
            }
        }
        eval.evaluateInitialize(1, false, 0);
        eval.evaluation(sample, yes);
        eval.evaluation(sample, no);
        check(Arrays.equals(eval.getMeasurement(), new double[]{0.5, Math.sqrt(0.5)}), "Mean and SD");
        System.out.println("PASS  Window warm-up, concept boundaries and summary statistics");
    }

    private static void numeric() {
        var x = new MSfileStream(HOLIDAY).nextInstance();
        x.setClassValue(0);
        var learner = new BaseLearner();
        learner.sc = new double[]{2};
        learner.sw = new double[]{1};
        learner.performance = new double[]{1};
        learner.forgettingFactor.setValue(1);
        learner.updatePerformance(new DoubleVector[]{new DoubleVector(new double[]{0, 1})}, x, 0, 1);
        check(learner.guardedUpdates == 1 && learner.sc[0] == 2 && learner.sw[0] == 1
                && learner.performance[0] == 2.0 / 3, "Invalid update");
        learner.updatePerformance(new DoubleVector[]{new DoubleVector(new double[]{1, 1})}, x, 1, 1);
        check(learner.guardedUpdates == 1 && learner.sc[0] == 3 && learner.sw[0] == 2
                && learner.performance[0] == 0.6, "Recovery");
        learner.sc[0] = learner.sw[0] = Double.MAX_VALUE;
        learner.updatePerformance(new DoubleVector[]{new DoubleVector()}, x, 0, 0);
        check(learner.performance[0] == 0.5, "Extreme totals");
        var model = new MSBC();
        model.targetDomainIndexOption.setValue(0);
        model.accuracyOption.setValue(1.0);
        model.prepareForUse();
        for (int i = 0; i < 12; i++) {
            x.setClassValue(i % 2);
            model.trainOnInstance(x);
        }
        check(model.getVotesForInstance(x).length == 0 && model.getWeightR() == 0
                && model.noEligibleVotes == 1, "Abstention");
        model.resetLearning();
        check(model.noEligibleVotes == 0 && model.getWeightR() == 0 && model.changeDetected == 0, "Reset");
        System.out.println("PASS  Numerical recovery, abstention and reset");
    }

    private static void replay() throws IOException {
        var settings = Settings.parse("run", "122", "18").settings();
        var streams = new Streams(settings);
        var demo = Runner.evaluate(settings.getFirst(), streams, 1);
        check(demo.accuracy().length == 384 && demo.empty() == 7 && demo.correct() == 326
                && Math.abs(demo.mean() - 0.8545186507506587) < 1e-12, "Holiday seed 1");
        var custom = Settings.parse("custom", "--source", DC, "--target", HOLIDAY, "--window", "38");
        var same = Runner.evaluate(custom.settings().getFirst(), streams, 1);
        check(Arrays.equals(demo.accuracy(), same.accuracy()) && Arrays.equals(demo.sourcePlus(),
                same.sourcePlus()), "Custom and preset trajectories differ");
        var artificial = Runner.evaluate(settings.getLast(), streams, 1);
        check(Math.abs(artificial.mean() - 0.9529826807385184) < 1e-12, "E2s seed 1");
        System.out.println("PASS  Holiday, equivalent custom command and synthetic replay");
    }

    public static void main(String[] args) throws Exception {
        options();
        scores();
        numeric();
        replay();
    }
}
