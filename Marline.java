import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;
import java.io.*;
import java.net.URI;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;

/** Source-file launcher. Run from the repository root with java Marline.java. */
public class Marline {
    private static final Path CACHE = Path.of(".marline");
    private static final String MAVEN = "https://repo.maven.apache.org/maven2/nz/ac/waikato/cms/";

    public static void main(String[] args) {
        try {
            if (!Files.isRegularFile(Path.of("GSResults.csv"))) {
                throw new IOException("Run this command from the directory containing GSResults.csv.");
            }
            if (args.length > 0 && Set.of("help", "-h", "--help").contains(args[0])) {
                System.out.print(Files.readString(Path.of("cli/usage.txt")));
                return;
            }
            if (args.length > 0 && args[0].equals("list")) {
                if (args.length != 1) throw new IOException("Usage: java Marline.java list");
                int id = 0;
                for (var line : Files.readAllLines(Path.of("GSResults.csv"))) {
                    System.out.println((id == 0 ? "ID" : id) + "," + line);
                    id++;
                }
                return;
            }
            System.exit(launch(args));
        } catch (Exception e) {
            System.err.println("MARLINE: " + e.getMessage());
            System.exit(1);
        }
    }

    private static int launch(String[] args) throws Exception {
        if (Runtime.version().feature() < 21)
            throw new IOException("Use JDK 21. Detected Java " + Runtime.version().feature() + ".");
        boolean test = args.length > 0 && args[0].equals("test");
        if (test && args.length != 1) throw new IOException("Usage: java Marline.java test");
        JavaCompiler compiler = ToolProvider.getSystemJavaCompiler();
        if (compiler == null) throw new IOException("Install a full JDK 21, including javac.");
        List<String> jars = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of("cli/dependencies.sha256"))) {
            String[] pin = line.trim().split("\\s+", 2);
            jars.add(dependency(pin[0], pin[1]).toString());
        }
        Path classes = Files.createTempDirectory(CACHE, "classes-");
        try {
            String cp = String.join(File.pathSeparator, jars);
            List<String> options = new ArrayList<>(List.of("-encoding", "UTF-8", "-proc:none",
                    "-classpath", cp, "-d", classes.toString()));
            for (String directory : test ? List.of("MARLINE", "cli", "tests") : List.of("MARLINE", "cli")) {
                try (var sources = Files.newDirectoryStream(Path.of(directory), "*.java")) {
                    for (Path source : sources) options.add(source.toString());
                }
            }
            if (compiler.run(null, null, null, options.toArray(String[]::new)) != 0) return 1;
            String java = Path.of(System.getProperty("java.home"), "bin",
                    File.separatorChar == '\\' ? "java.exe" : "java").toString();
            List<String> command = new ArrayList<>(List.of(java, "-cp", classes + File.pathSeparator + cp,
                    test ? "msbc.Checks" : "msbc.Runner"));
            if (!test) Collections.addAll(command, args);
            return new ProcessBuilder(command).inheritIO().start().waitFor();
        } finally {
            try (var files = Files.walk(classes)) {
                for (var f : files.sorted(Comparator.reverseOrder()).toList()) Files.deleteIfExists(f);
            }
        }
    }

    private static Path dependency(String expected, String artifact) throws Exception {
        Path lib = Files.createDirectories(CACHE.resolve("lib"));
        Path jar = lib.resolve(Path.of(artifact).getFileName());
        if (!Files.exists(jar)) {
            Path part = Files.createTempFile(lib, "download-", ".part");
            String url = MAVEN + artifact;
            try {
                System.err.println("Downloading " + url);
                var connection = URI.create(url).toURL().openConnection();
                connection.setConnectTimeout(15000);
                connection.setReadTimeout(60000);
                try (InputStream in = connection.getInputStream()) {
                    Files.copy(in, part, StandardCopyOption.REPLACE_EXISTING);
                } catch (IOException javaError) {
                    // curl also supports system certificate stores and HTTPS_PROXY.
                    System.err.println("Java download failed. Retrying with curl over HTTPS.");
                    try {
                        int status = new ProcessBuilder("curl", "--disable", "--fail", "--silent",
                                "--show-error", "--proto", "=https", "--connect-timeout", "15",
                                "--max-time", "120", "--output", part.toString(), url)
                                .inheritIO().start().waitFor();
                        if (status != 0) throw new IOException("exit " + status);
                    } catch (IOException curlError) {
                        throw new IOException("Java: " + javaError.getMessage()
                                + ", curl: " + curlError.getMessage());
                    }
                }
                verify(part, expected);
                Files.move(part, jar);
            } catch (IOException e) {
                throw new IOException("Could not install " + jar + " (" + e.getMessage()
                        + "). See docs/USAGE.md for offline setup.", e);
            } finally {
                Files.deleteIfExists(part);
            }
        }
        verify(jar, expected);
        return jar;
    }

    private static void verify(Path jar, String expected) throws Exception {
        var hash = MessageDigest.getInstance("SHA-256");
        try (var in = Files.newInputStream(jar)) {
            byte[] block = new byte[65536];
            for (int n; (n = in.read(block)) != -1; ) hash.update(block, 0, n);
        }
        if (!HexFormat.of().formatHex(hash.digest()).equals(expected)) {
            throw new IOException("SHA-256 mismatch for " + jar + ". Replace it with the pinned file.");
        }
    }
}
