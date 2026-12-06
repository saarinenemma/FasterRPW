/*
================================================================================
FILE: src/optimaltransport/GTTransportBigInt.java
PURPOSE:
  Arbitrary-precision BigInteger fallback implementation of the Gabow-Tarjan scaling min-cost partial matching solver, preventing 64-bit integer overflow when exponent p or scaling factor (n/delta)^p is large.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - None (leaf module)

REFERENCED BY (Internal files that import/call/reference this file):
  - src/optimaltransport/Mapping.java

ENTRY POINT / MAIN API:
  GTTransportBigInt(int n, BigInteger[] supplyA, BigInteger[] demandB, BigInteger[][] cost, BigInteger maxAllowedCost, boolean enablePruning) / boolean solve(BigInteger targetFlow) -> Exact arbitrary-precision min-cost partial matching.
================================================================================
*/

package optimaltransport;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.MathContext;
import java.util.ArrayList;
import java.util.Arrays;

public class GTTransportBigInt {
        private BigInteger[][] CBA;
        private BigInteger[][] CAB;
        private boolean[][] prunedBA;
        private boolean[][] prunedAB;

        private int totalCapacity;
        private BigInteger[] y;
        private int[][] capacityAB;
        private int[][] capacityBA;
        private boolean[] bFree;
        private boolean[] aFree;
        private int n;
        private int[] vertexVisited;

        private long timeTaken;
        private int iterations;
        private int APLengths;
        private ArrayList<ArrayList<Object>> APinfo;
        private boolean recordPlan = false;
        private ArrayList<int[]> apPaths;
        private ArrayList<int[]> defInfo = new ArrayList<int[]>();
        private int[][] finalCapacity;
        private int[] stopStep = new int[6];

        public double[][] getAPPathsUpTo(int apStep, double frac, double s1) {
                if (!recordPlan || apPaths == null || apPaths.isEmpty() || apStep < 0) {
                        return new double[0][0];
                }
                int limit = Math.min(apStep, apPaths.size() - 1);
                double[][] out = new double[limit + 1][];
                for (int idx = 0; idx <= limit; idx++) {
                        int[] rec = apPaths.get(idx);
                        double stepMass = (idx == limit ? frac * rec[0] : (double) rec[0]) / s1;
                        double[] row = new double[rec.length];
                        row[0] = stepMass;
                        for (int j = 1; j < rec.length; j++) {
                                row[j] = (double) rec[j];
                        }
                        out[idx] = row;
                }
                return out;
        }

        public double[][] getFlowAtStep(int apStep, double frac, double s1) {
                double[][] flow = new double[n][n];
                if (!recordPlan || apPaths == null || apPaths.isEmpty() || apStep < 0) {
                        return flow;
                }
                int limit = Math.min(apStep, apPaths.size() - 1);
                for (int idx = 0; idx <= limit; idx++) {
                        int[] rec = apPaths.get(idx);
                        double stepMass = (idx == limit ? frac * rec[0] : (double) rec[0]) / s1;
                        if (stepMass <= 0.0) {
                                continue;
                        }
                        for (int j = 1; j < rec.length - 1; j++) {
                                int u = rec[j];
                                int v = rec[j + 1];
                                if (u >= n) {
                                        flow[u - n][v] -= stepMass;
                                } else {
                                        flow[v - n][u] += stepMass;
                                }
                        }
                }
                return flow;
        }

        public int[][] getSolution() {
                return finalCapacity;
        }

        public double timeTakenInSeconds() {
                return timeTaken / 1000.;
        }

        public int getIterations() {
                return iterations;
        }

        public int APLengths() {
                return APLengths;
        }

        public ArrayList<int[]> getDefInfo() {
                return defInfo;
        }

        public int totalCapacity() {
                return totalCapacity;
        }

        public int[] getStopStep() {
                return stopStep;
        }

        /**
         * Returns APinfo rows as double[][] so Python can consume exact arbitrary-precision
         * APnetcost * (s2 / s1) values without long overflow.
         * Columns: [iterations, ap_len, beta, scaled_ap_cost_double]
         */
        public double[][] getAPinfoDouble(double s2OverS1) {
                double[][] res = new double[APinfo.size()][4];
                BigDecimal scaleBD = BigDecimal.valueOf(s2OverS1);
                for (int i = 0; i < APinfo.size(); i++) {
                        ArrayList<Object> row = APinfo.get(i);
                        res[i][0] = ((Long) row.get(0)).doubleValue();
                        res[i][1] = ((Long) row.get(1)).doubleValue();
                        res[i][2] = ((Long) row.get(2)).doubleValue();
                        BigInteger netCostBI = (BigInteger) row.get(3);
                        res[i][3] = new BigDecimal(netCostBI).multiply(scaleBD, MathContext.DECIMAL128).doubleValue();
                }
                return res;
        }

        public GTTransportBigInt(BigInteger[][] C, boolean[][] prunedABIn, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check) {
                this(C, prunedABIn, supplies, demands, n, max_iters, s1, s2, p, check, false);
        }

        public GTTransportBigInt(BigInteger[][] C, boolean[][] prunedABIn, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check, boolean recordPlan) {
                this.recordPlan = recordPlan;
                if (recordPlan) {
                        this.apPaths = new ArrayList<int[]>();
                }
                long startTime = System.currentTimeMillis();
                this.n = n;

                long totalCapacityLong = 0;
                long curTransposed = 0;
                BigInteger curCost = BigInteger.ZERO;
                for (int val : supplies) totalCapacityLong += Long.valueOf(val);
                this.totalCapacity = (int) totalCapacityLong;

                CAB = C;
                CBA = transposeBigInt(C);

                if (prunedABIn != null) {
                        this.prunedAB = prunedABIn;
                        this.prunedBA = GTTransport.transposeBool(prunedABIn);
                } else {
                        this.prunedAB = new boolean[n][n];
                        this.prunedBA = new boolean[n][n];
                }

                bFree = new boolean[n];
                aFree = new boolean[n];
                APinfo = new ArrayList<ArrayList<Object>>();

                for (int i = 0; i < n; i++) {
                        bFree[i] = supplies[i] != 0;
                        aFree[i] = demands[i] != 0;
                }

                y = new BigInteger[2 * n];
                Arrays.fill(y, BigInteger.ZERO);

                int[] deficiencyB = supplies;
                int[] deficiencyA = demands;
                capacityAB = new int[n][n];
                capacityBA = new int[n][n];

                for (int i = 0; i < n; i++) {
                        for (int j = 0; j < n; j++) {
                                if (!prunedBA[i][j]) {
                                        capacityBA[i][j] = Math.min(deficiencyB[i], deficiencyA[j]);
                                }
                        }
                }

                ArrayList<Integer> path = new ArrayList<Integer>(2 * n);
                BigDecimal s2OverS1BD = BigDecimal.valueOf(s2 / s1);

                while (GTTransport.any(bFree) && (iterations < max_iters)) {
                        if (check) {
                                double lhs = Math.pow((s1 - curTransposed) / s1, p);
                                double rhs = new BigDecimal(curCost).multiply(s2OverS1BD, MathContext.DECIMAL128).doubleValue();
                                if (lhs < rhs) {
                                        break;
                                }
                        }
                        iterations++;

                        BigInteger[] lv = new BigInteger[2 * n];
                        BigInteger distAF = null;
                        boolean[] finalDist = new boolean[2 * n];
                        for (int i = 0; i < n; i++) {
                                if (bFree[i]) {
                                        lv[i] = BigInteger.ZERO;
                                }
                        }

                        for (int i = 0; i < 2 * n; i++) {
                                BigInteger minDist = null;
                                int minIndex = -1;
                                for (int v = 0; v < 2 * n; v++) {
                                        if (!finalDist[v] && lv[v] != null) {
                                                if (minDist == null || lv[v].compareTo(minDist) < 0) {
                                                        minDist = lv[v];
                                                        minIndex = v;
                                                }
                                        }
                                }
                                if (minIndex == -1) {
                                        break;
                                }
                                finalDist[minIndex] = true;

                                if (minIndex < n) {
                                        for (int a = 0; a < n; a++) {
                                                if (!prunedBA[minIndex][a] && capacityBA[minIndex][a] > 0) {
                                                        int aIndex = a + n;
                                                        BigInteger newDist = lv[minIndex]
                                                                .add(CBA[minIndex][a])
                                                                .add(BigInteger.ONE)
                                                                .subtract(y[minIndex])
                                                                .subtract(y[aIndex]);
                                                        if (lv[aIndex] == null || newDist.compareTo(lv[aIndex]) < 0) {
                                                                lv[aIndex] = newDist;
                                                        }
                                                }
                                        }
                                } else {
                                        int a = minIndex - n;
                                        if (aFree[a]) {
                                                distAF = lv[minIndex];
                                                break;
                                        }
                                        for (int b = 0; b < n; b++) {
                                                if (!prunedAB[a][b] && capacityAB[a][b] > 0) {
                                                        BigInteger newDist = lv[minIndex]
                                                                .add(y[a + n])
                                                                .add(y[b])
                                                                .subtract(CAB[a][b]);
                                                        if (lv[b] == null || newDist.compareTo(lv[b]) < 0) {
                                                                lv[b] = newDist;
                                                        }
                                                }
                                        }
                                }
                        }

                        if (distAF == null) {
                                break;
                        }

                        for (int i = 0; i < lv.length; i++) {
                                if (lv[i] != null && lv[i].compareTo(distAF) < 0) {
                                        BigInteger delta = distAF.subtract(lv[i]);
                                        if (i < n) {
                                                y[i] = y[i].add(delta);
                                        } else {
                                                y[i] = y[i].subtract(delta);
                                        }
                                }
                        }

                        vertexVisited = new int[2 * n];
                        for (int i = 0; i < n; i++) {
                                vertexVisited[i] = n - 1;
                        }
                        for (int i = 0; i < n; i++) {
                                vertexVisited[i + n] = -1;
                        }

                        for (int vertex = 0; vertex < n; vertex++) {
                                if (bFree[vertex]) {
                                        while (deficiencyB[vertex] > 0 && vertexVisited[vertex] < 2 * n - 1) {
                                                ArrayList<Integer> ap = findAP(vertex, path);
                                                if (ap.size() == 0) {
                                                        break;
                                                }
                                                APLengths += ap.size() - 1;

                                                int beta = Integer.min(deficiencyB[ap.get(0)], deficiencyA[ap.get(ap.size() - 1) - n]);
                                                for (int j = 0; j < ap.size() - 1; j++) {
                                                        int u = ap.get(j);
                                                        int v = ap.get(j + 1);
                                                        if (u >= n) {
                                                                beta = Integer.min(beta, capacityAB[u - n][v]);
                                                        } else {
                                                                beta = Integer.min(beta, capacityBA[u][v - n]);
                                                        }
                                                }

                                                BigInteger betaBI = BigInteger.valueOf(beta);
                                                BigInteger APnetcost = BigInteger.ZERO;
                                                for (int j = 0; j < ap.size() - 1; j++) {
                                                        int u = ap.get(j);
                                                        int v = ap.get(j + 1);
                                                        if (u >= n) {
                                                                capacityAB[u - n][v] -= beta;
                                                                capacityBA[v][u - n] += beta;
                                                                if (capacityAB[u - n][v] > 0) {
                                                                        vertexVisited[u] = v - 1;
                                                                }
                                                                APnetcost = APnetcost.subtract(CAB[u - n][v].multiply(betaBI));
                                                        } else {
                                                                capacityBA[u][v - n] -= beta;
                                                                capacityAB[v - n][u] += beta;
                                                                if (capacityBA[u][v - n] > 0) {
                                                                        vertexVisited[u] = v - 1;
                                                                }
                                                                APnetcost = APnetcost.add(CBA[u][v - n].multiply(betaBI));
                                                        }
                                                }

                                                ArrayList<Object> temp = new ArrayList<Object>();
                                                temp.add((long) iterations);
                                                temp.add((long) (ap.size() - 1));
                                                temp.add((long) beta);
                                                temp.add(APnetcost);
                                                APinfo.add(temp);
                                                if (recordPlan) {
                                                        int[] rec = new int[ap.size() + 1];
                                                        rec[0] = beta;
                                                        for (int j = 0; j < ap.size(); j++) {
                                                                rec[j + 1] = ap.get(j);
                                                        }
                                                        apPaths.add(rec);
                                                }

                                                curTransposed += Long.valueOf(beta);
                                                curCost = curCost.add(APnetcost);

                                                int first = ap.get(0);
                                                deficiencyB[first] -= beta;
                                                if (deficiencyB[first] == 0) {
                                                        bFree[first] = false;
                                                }

                                                int last = ap.get(ap.size() - 1) - n;
                                                deficiencyA[last] -= beta;
                                                if (deficiencyA[last] == 0) {
                                                        aFree[last] = false;
                                                }

                                                int[] def = new int[2 * n];
                                                for (int i = 0; i < n; i++) {
                                                        def[i] = deficiencyB[i];
                                                        def[i + n] = deficiencyA[i];
                                                }
                                                defInfo.add(def);
                                        }
                                }
                        }
                }

                finalCapacity = new int[2 * n][2 * n];
                for (int i = 0; i < n; i++) {
                        for (int j = 0; j < n; j++) {
                                finalCapacity[i + n][j] = capacityAB[i][j];
                                finalCapacity[i][j + n] = capacityBA[i][j];
                        }
                }
                timeTaken = System.currentTimeMillis() - startTime;
        }

        private ArrayList<Integer> findAP(int start, ArrayList<Integer> path) {
                path.clear();
                path.add(start);
                while (!path.isEmpty()) {
                        int end = path.get(path.size() - 1);
                        if (end >= n && aFree[end - n]) {
                                return path;
                        }
                        boolean backtrack = true;
                        int rangeStart = vertexVisited[end] + 1;
                        int rangeEnd = end < n ? 2 * n : n;
                        for (int i = rangeStart; i < rangeEnd; i++) {
                                vertexVisited[end] = i;
                                if (end < n) {
                                        int a = i - n;
                                        if (!prunedBA[end][a] && capacityBA[end][a] > 0
                                                && CBA[end][a].add(BigInteger.ONE).subtract(y[end]).subtract(y[a + n]).signum() == 0) {
                                                backtrack = false;
                                                path.add(i);
                                                break;
                                        }
                                } else {
                                        int a = end - n;
                                        if (!prunedAB[a][i] && capacityAB[a][i] > 0
                                                && y[a + n].add(y[i]).compareTo(CAB[a][i]) == 0) {
                                                backtrack = false;
                                                path.add(i);
                                                break;
                                        }
                                }
                        }
                        if (backtrack) {
                                path.remove(path.size() - 1);
                        }
                }
                return path;
        }

        public static BigInteger[][] transposeBigInt(BigInteger[][] matrix) {
                BigInteger[][] t = new BigInteger[matrix.length][matrix[0].length];
                for (int i = 0; i < matrix.length; i++) {
                        for (int j = 0; j < matrix[0].length; j++) {
                                t[j][i] = matrix[i][j];
                        }
                }
                return t;
        }
}
