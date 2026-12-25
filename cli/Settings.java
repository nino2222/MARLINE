package msbc;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/** The CSV row number is the public setting ID. Keep the original row order. */
record Settings(String id, String mode, Path target, List<Path> sources,
                String learner, String detector, int size, double theta, double sigma,
                int window, int segment) {
    int windowFor(int n) { return window == -1 ? Math.max(1, n / 10) : window; }
    int segmentFor(int n) { return segment == 0 ? n : segment; }

    private static Settings preset(int id, String row, String extra) {
        String[] c = row.split(",");
        String name = c[1];
        boolean real = !name.startsWith("E");
        Path dir = Path.of("DataSets", real ? "Real" : "Artificial");
        Path src = dir.resolve("Source");
        List<Path> sources = new ArrayList<>();
        switch (c[0]) {
            case "wo" -> { }
            case "ws" -> sources.add(dir.resolve(name.equals("weekday.arff")
                    ? "DCweekend.arff" : "DCweekday.arff"));
            case "wss" -> {
                if (name.startsWith("E2i")) {
                    for (int i = 1; i <= 6; i++) sources.add(src.resolve("E2i_s" + i + ".arff"));
                } else {
                    sources.add(src.resolve(name.split("_")[0] + "_s.arff"));
                }
            }
            case "wns" -> {
                if (extra == null) throw new IllegalArgumentException("ID " + id
                        + " needs --non-similar FILE. See docs/USAGE.md or select bundled.");
                sources.add(Path.of(extra));
            }
            default -> throw new IllegalArgumentException("Unknown source type " + c[0]);
        }
        int length = real ? 0 : 2 * Integer.parseInt(name.split("_t")[1].split("\\.")[0]);
        return new Settings(Integer.toString(id), c[0], dir.resolve(name), sources, c[2], c[3],
                Integer.parseInt(c[4]), Double.parseDouble(c[5]), Double.parseDouble(c[6]),
                real ? -1 : 0, length);
    }

    private static int positive(String flag, String value) {
        try {
            int n = Integer.parseInt(value);
            if (n > 0) return n;
        } catch (NumberFormatException ignored) { }
        throw new IllegalArgumentException(flag + " expects a positive integer, got " + value);
    }

    private static double fraction(String flag, String value) {
        try {
            double n = Double.parseDouble(value);
            if (n >= 0 && n <= 1) return n;
        } catch (NumberFormatException ignored) { }
        throw new IllegalArgumentException(flag + " expects a number in [0, 1], got " + value);
    }

    private static Settings custom(Map<String, String> flags, List<Path> sources) {
        if (!flags.containsKey("--target")) throw new IllegalArgumentException("Specify --target FILE.");
        if (flags.containsKey("--window") && flags.containsKey("--segment"))
            throw new IllegalArgumentException("Choose either --window or --segment.");
        String learner = switch (flags.getOrDefault("--learner", "bag")) {
            case "bag" -> "meta.OzaBag";
            case "boost" -> "meta.OzaBoost";
            default -> throw new IllegalArgumentException("--learner expects bag or boost.");
        };
        String detector = switch (flags.getOrDefault("--detector", "hddm")) {
            case "hddm" -> "HDDM_A_Test";
            case "ddm" -> "DDM";
            default -> throw new IllegalArgumentException("--detector expects ddm or hddm.");
        };
        return new Settings("custom", "custom", Path.of(flags.get("--target")), sources,
                learner, detector, positive("--size", flags.getOrDefault("--size", "13")),
                fraction("--theta", flags.getOrDefault("--theta", "0.90")),
                fraction("--sigma", flags.getOrDefault("--sigma", "0.60")),
                flags.containsKey("--window") ? positive("--window", flags.get("--window")) : 0,
                flags.containsKey("--segment") ? positive("--segment", flags.get("--segment")) : 0);
    }

    private static List<Settings> presets(List<String> names, String extra) throws IOException {
        List<String> rows = Files.readAllLines(Path.of("GSResults.csv"));
        if (names.isEmpty()) throw new IllegalArgumentException("Specify an ID or real, bundled or all.");
        Set<Integer> ids = new LinkedHashSet<>();
        if (names.size() == 1 && Set.of("real", "bundled", "all").contains(names.getFirst())) {
            String group = names.getFirst();
            for (int id = 1; id < rows.size(); id++) {
                String row = rows.get(id);
                if (group.equals("real") && row.split(",")[1].startsWith("E")) continue;
                if (group.equals("bundled") && row.startsWith("wns,")) continue;
                ids.add(id);
            }
        } else {
            for (String name : names) {
                int id = positive("ID", name);
                if (id >= rows.size()) throw new IllegalArgumentException("Unknown setting ID " + id);
                if (!ids.add(id)) throw new IllegalArgumentException("Duplicate setting ID " + id);
            }
        }
        List<Settings> result = new ArrayList<>();
        for (int id : ids) result.add(preset(id, rows.get(id), extra));
        if (extra != null && result.stream().noneMatch(s -> s.mode.equals("wns")))
            throw new IllegalArgumentException("--non-similar only applies to wns settings.");
        return result;
    }

    record Plan(List<Settings> settings, int seed, int runs, int jobs, Path out) { }

    static Plan parse(String... args) throws IOException {
        if (args.length == 0) args = new String[]{"run", "122"};
        boolean custom = args[0].equals("custom");
        if (!custom && !args[0].equals("run"))
            throw new IllegalArgumentException("Unknown command " + args[0]);
        Set<String> common = Set.of("--seed", "--runs", "--jobs", "--out");
        Set<String> specific = custom ? Set.of("--target", "--source", "--learner", "--detector",
                "--size", "--theta", "--sigma", "--window", "--segment") : Set.of("--non-similar");
        List<String> names = new ArrayList<>();
        List<Path> sources = new ArrayList<>();
        Map<String, String> flags = new HashMap<>();
        for (int i = 1; i < args.length; i++) {
            String key = args[i];
            if (!custom && !key.startsWith("-")) {
                names.add(key);
                continue;
            }
            if (!common.contains(key) && !specific.contains(key))
                throw new IllegalArgumentException("Unexpected argument " + key);
            if (++i == args.length || args[i].startsWith("--") || args[i].isBlank())
                throw new IllegalArgumentException("Missing value for " + key);
            if (key.equals("--source")) sources.add(Path.of(args[i]));
            else if (flags.put(key, args[i]) != null)
                throw new IllegalArgumentException("Duplicate option " + key);
        }
        List<Settings> settings = custom ? List.of(custom(flags, sources))
                : presets(names, flags.get("--non-similar"));
        int seed = positive("--seed", flags.getOrDefault("--seed", "1"));
        int runs = positive("--runs", flags.getOrDefault("--runs", "1"));
        if ((long) seed + runs - 1 > Integer.MAX_VALUE)
            throw new IllegalArgumentException("Last seed exceeds the integer range.");
        int jobs = positive("--jobs", flags.getOrDefault("--jobs", "1"));
        return new Plan(settings, seed, runs, Math.min(runs, jobs),
                flags.containsKey("--out") ? Path.of(flags.get("--out")) : null);
    }
}
