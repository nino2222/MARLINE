package msbc;

import Others.MSfileStream;
import Others.MultiSourceInstance;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/** Load each file once. Each run makes its own instances before changing anything. */
final class Streams {
    private final Map<Path, List<MultiSourceInstance>> cache = new HashMap<>();

    List<MultiSourceInstance> get(Path path) { return cache.get(path); }

    Streams(List<Settings> settings) throws IOException {
        for (Settings s : settings) {
            int width = read(s.target());
            for (Path source : s.sources()) {
                int sourceWidth = read(source);
                if (Files.isSameFile(s.target(), source))
                    throw new IOException("Source and target are the same file: " + source);
                if (sourceWidth != width)
                    throw new IOException("Different feature counts in " + source + " and " + s.target());
            }
        }
    }

    private int read(Path path) throws IOException {
        if (!Files.isRegularFile(path) || !Files.isReadable(path))
            throw new IOException("Cannot read ARFF file: " + path);
        if (!cache.containsKey(path)) {
            try {
                int expected = checkRows(path);
                var input = new MSfileStream(path.toString());
                List<MultiSourceInstance> rows = new ArrayList<>(expected);
                while (input.hasMoreInstances()) rows.add(input.nextInstance());
                if (rows.size() != expected)
                    throw new IOException("ARFF reader returned " + rows.size() + " of " + expected + " rows");
                var first = rows.getFirst();
                var label = first.classAttribute();
                if (!label.isNominal() || label.numValues() != 2 || !label.value(0).equals("0")
                        || !label.value(1).equals("1"))
                    throw new IOException("The last attribute must be nominal {0,1}");
                for (int i = 0; i < first.classIndex(); i++) {
                    if (!first.attribute(i).isNumeric()) throw new IOException("Use numeric predictors only");
                }
                cache.put(path, rows);
            } catch (RuntimeException | IOException e) {
                throw new IOException(path + ": " + e.getMessage(), e);
            }
        }
        return get(path).getFirst().classIndex();
    }

    // MOA can silently coerce invalid labels or stop on malformed input.
    private static int checkRows(Path path) throws IOException {
        boolean data = false;
        int width = 0, count = 0, number = 0;
        try (var reader = Files.newBufferedReader(path)) {
            for (String line; (line = reader.readLine()) != null; ) {
                number++;
                line = line.strip();
                if (line.isEmpty() || line.startsWith("%")) continue;
                if (!data) {
                    if (line.regionMatches(true, 0, "@attribute", 0, 10)) width++;
                    if (line.equalsIgnoreCase("@data")) data = true;
                    continue;
                }
                String[] fields = line.split(",", -1);
                if (width < 2 || fields.length != width)
                    throw new IOException("Check the number of dense ARFF fields on line " + number);
                for (int i = 0; i < width - 1; i++) {
                    try {
                        if (Double.isFinite(Double.parseDouble(fields[i]))) continue;
                    } catch (NumberFormatException ignored) { }
                    throw new IOException("Expected a finite number on line " + number + ", column " + (i + 1));
                }
                String label = fields[width - 1].strip();
                if (!label.equals("0") && !label.equals("1"))
                    throw new IOException("Expected class 0 or 1 on line " + number);
                count++;
            }
        }
        if (count == 0) throw new IOException("Expected @data followed by labelled rows");
        return count;
    }
}
