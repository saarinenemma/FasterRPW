/*
================================================================================
FILE: src/optimaltransport/GTTransport.java
PURPOSE:
  64-bit long-integer implementation of the Gabow-Tarjan scaling min-cost partial
  matching solver using lazy per-vertex edge pruning and quantization. Eliminates
  all upfront n x n pruning masks, cost transposes, and dense capacity matrices;
  each supply vertex row C[.][b] is filtered against maxAllowedCost and quantized
  on demand only if Dijkstra reaches vertex b prior to early crossover termination.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - None (leaf module)

REFERENCED BY (Internal files that import/call/reference this file):
  - src/optimaltransport/Mapping.java

ENTRY POINT / MAIN API:
  GTTransport(double[][] rawC, double maxAllowedCost, int[] supplies, int[] demands, ...)
  -> Solves min-cost partial bipartite matching under 64-bit integer arithmetic.
================================================================================
*/

package optimaltransport;

import java.util.ArrayList;
import java.util.Arrays;

public class GTTransport {
        // Lazy per-supply-vertex sparse adjacency structures (indexed by supply b in [0, n))
        private double[][] rawC;           // [demand a][supply b]
        private long[][] preScaledC;       // Optional legacy pre-scaled [demand a][supply b]
        private double maxAllowedCost;
        private double s2Scale;
        private int[] suppliesInit;
        private int[] demandsInit;

        private boolean[] rowExpanded;
        private int[][] adjB;              // Surviving demand indices a for supply b
        private long[][] costB;            // Quantized integer weights ceil(C[a][b] / s2)
        private int[][] capBA;             // Residual forward capacity b -> a
        private int[][] revIdxB;           // Index inside revAdjA[a] for (b, eIdx), or -1 if never pushed

        // Dynamic reverse residual edges (indexed by demand a in [0, n)), populated only when flow > 0
        private IntList[] revAdjA;         // Supply vertex b
        private LongList[] revCostA;       // Quantized integer weight
        private IntList[] revCapA;         // Residual backward capacity a -> b
        private IntList[] revFwdIdxA;      // Corresponding edge index inside adjB[b]

        private int totalCapacity;
        private long[] y;
        private boolean[] bFree;
        private boolean[] aFree;
        private int n;
        private int[] vertexVisited;

        private long timeTaken;
        private long timeTakenAugment;

        private int iterations;
        private int APLengths;
        private ArrayList<ArrayList<Long>> APinfo;
        private boolean recordPlan = false;
        private ArrayList<int[]> apPaths;
        private ArrayList<int[]> defInfo = new ArrayList<int[]>();
        private ArrayList<long[]> dualInfo = new ArrayList<long[]>();

        private int numAPCalls = 0;
        private ArrayList<Integer> path;
        private ArrayList<Integer> pathEdgeIdx;

        private int[] stopStep = new int[6];
        private int[] logRatio;

        // Lightweight primitive dynamic lists to avoid Integer/Long boxing overhead
        private static final class IntList {
                int[] data = new int[4];
                int size = 0;

                void add(int val) {
                        if (size == data.length) {
                                data = Arrays.copyOf(data, data.length << 1);
                        }
                        data[size++] = val;
                }
        }

        private static final class LongList {
                long[] data = new long[4];
                int size = 0;

                void add(long val) {
                        if (size == data.length) {
                                data = Arrays.copyOf(data, data.length << 1);
                        }
                        data[size++] = val;
                }
        }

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
                int[][] finalCapacity = new int[2 * n][2 * n];
                for (int b = 0; b < n; b++) {
                        if (!rowExpanded[b]) {
                                continue;
                        }
                        int[] nbrs = adjB[b];
                        int[] caps = capBA[b];
                        for (int eIdx = 0; eIdx < nbrs.length; eIdx++) {
                                finalCapacity[b][nbrs[eIdx] + n] = caps[eIdx];
                        }
                }
                for (int a = 0; a < n; a++) {
                        IntList rNbrs = revAdjA[a];
                        IntList rCaps = revCapA[a];
                        for (int rIdx = 0; rIdx < rNbrs.size; rIdx++) {
                                finalCapacity[a + n][rNbrs.data[rIdx]] = rCaps.data[rIdx];
                        }
                }
                return finalCapacity;
        }

        public double timeTakenInSeconds() {
                return timeTaken / 1000.;
        }

        public double timeTakenAugmentInSeconds() {
                return (double) timeTakenAugment / 1E9;
        }

        public int getIterations() {
                return iterations;
        }

        public int getNumAPCalls() {
                return this.numAPCalls;
        }

        public int APLengths() {
                return APLengths;
        }

        public long[][] getAPinfo() {
                long[][] res = APinfo.stream().map(u -> u.stream().mapToLong(i -> i).toArray()).toArray(long[][]::new);
                return res;
        }

        public ArrayList<int[]> getDefInfo() {
                return defInfo;
        }

        public ArrayList<long[]> getDualInfo() {
                return dualInfo;
        }

        public int totalCapacity() {
                return totalCapacity;
        }

        public int[] getStopStep() {
                return stopStep;
        }

        public long[] getY() {
                return y;
        }

        @Override
        public String toString() {
                return "GTTransport [timeTaken=" + timeTaken + ", iterations=" + iterations + ", APLengths=" + APLengths + "]";
        }

        // Legacy constructors preserved for backwards compatibility with any direct Java callers
        public GTTransport(long[][] C, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check) {
                this(C, null, supplies, demands, n, max_iters, s1, s2, p, check, false);
        }

        public GTTransport(long[][] C, boolean[][] prunedABIn, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check) {
                this(C, prunedABIn, supplies, demands, n, max_iters, s1, s2, p, check, false);
        }

        public GTTransport(long[][] C, boolean[][] prunedABIn, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check, boolean recordPlan) {
                this.preScaledC = C;
                this.rawC = null;
                this.maxAllowedCost = Double.POSITIVE_INFINITY;
                this.s2Scale = s2;
                runSolver(prunedABIn, supplies, demands, n, max_iters, s1, s2, p, check, recordPlan);
        }

        // Primary lazy-pruning constructor: scans C[a][b] <= maxAllowedCost on demand per vertex b
        public GTTransport(
                double[][] rawC,
                double maxAllowedCost,
                int[] supplies,
                int[] demands,
                int n,
                int max_iters,
                double s1,
                double s2,
                int p,
                boolean check,
                boolean recordPlan
        ) {
                this.rawC = rawC;
                this.preScaledC = null;
                this.maxAllowedCost = maxAllowedCost;
                this.s2Scale = s2;
                runSolver(null, supplies, demands, n, max_iters, s1, s2, p, check, recordPlan);
        }

        private void ensureSupplyRowExpanded(int b, boolean[][] legacyPrunedAB) {
                if (rowExpanded[b]) {
                        return;
                }
                rowExpanded[b] = true;

                int supB = suppliesInit[b];
                if (supB <= 0) {
                        adjB[b] = new int[0];
                        costB[b] = new long[0];
                        capBA[b] = new int[0];
                        revIdxB[b] = new int[0];
                        return;
                }

                int[] tmpA = new int[n];
                long[] tmpC = new long[n];
                int[] tmpCap = new int[n];
                int count = 0;

                if (rawC != null) {
                        double cutoff = this.maxAllowedCost;
                        double denom = this.s2Scale;
                        for (int a = 0; a < n; a++) {
                                double cVal = rawC[a][b];
                                if (cVal <= cutoff) {
                                        int cap = Math.min(supB, demandsInit[a]);
                                        if (cap > 0) {
                                                tmpA[count] = a;
                                                tmpC[count] = (long) Math.ceil(cVal / denom);
                                                tmpCap[count] = cap;
                                                count++;
                                        }
                                }
                        }
                } else {
                        for (int a = 0; a < n; a++) {
                                if (legacyPrunedAB == null || !legacyPrunedAB[a][b]) {
                                        int cap = Math.min(supB, demandsInit[a]);
                                        if (cap > 0) {
                                                tmpA[count] = a;
                                                tmpC[count] = preScaledC[a][b];
                                                tmpCap[count] = cap;
                                                count++;
                                        }
                                }
                        }
                }

                adjB[b] = Arrays.copyOf(tmpA, count);
                costB[b] = Arrays.copyOf(tmpC, count);
                capBA[b] = Arrays.copyOf(tmpCap, count);
                int[] rIdx = new int[count];
                Arrays.fill(rIdx, -1);
                revIdxB[b] = rIdx;
        }

        private void runSolver(
                boolean[][] legacyPrunedAB,
                int[] supplies,
                int[] demands,
                int n,
                int max_iters,
                double s1,
                double s2,
                int p,
                boolean check,
                boolean recordPlan
        ) {
                this.recordPlan = recordPlan;
                if (recordPlan) {
                        this.apPaths = new ArrayList<int[]>();
                }
                long startTime = System.currentTimeMillis();
                this.n = n;
                this.suppliesInit = supplies.clone();
                this.demandsInit = demands.clone();

                logRatio = new int[]{55, 60, 75, 95, 98, 100};

                long totalCapacityLong = 0;
                long curTransposed = 0;
                long curCost = 0;
                for (int val : supplies) {
                        totalCapacityLong += (long) val;
                }
                this.totalCapacity = (int) totalCapacityLong;

                this.rowExpanded = new boolean[n];
                this.adjB = new int[n][];
                this.costB = new long[n][];
                this.capBA = new int[n][];
                this.revIdxB = new int[n][];

                this.revAdjA = new IntList[n];
                this.revCostA = new LongList[n];
                this.revCapA = new IntList[n];
                this.revFwdIdxA = new IntList[n];
                for (int a = 0; a < n; a++) {
                        revAdjA[a] = new IntList();
                        revCostA[a] = new LongList();
                        revCapA[a] = new IntList();
                        revFwdIdxA[a] = new IntList();
                }

                bFree = new boolean[n];
                aFree = new boolean[n];
                APinfo = new ArrayList<ArrayList<Long>>();

                for (int i = 0; i < n; i++) {
                        bFree[i] = supplies[i] != 0;
                        aFree[i] = demands[i] != 0;
                }

                y = new long[2 * n];
                int[] deficiencyB = supplies;
                int[] deficiencyA = demands;

                path = new ArrayList<Integer>(2 * n);
                pathEdgeIdx = new ArrayList<Integer>(2 * n);

                long[] lv = new long[2 * n];
                boolean[] finalDist = new boolean[2 * n];
                vertexVisited = new int[2 * n];

                while (any(bFree) && (iterations < max_iters) && (!check || Math.pow((s1 - curTransposed) / s1, p) >= ((curCost * s2) / s1))) {
                        dualInfo.add(y.clone());
                        iterations++;

                        long distAF = Long.MAX_VALUE;
                        Arrays.fill(lv, Long.MAX_VALUE);
                        Arrays.fill(finalDist, false);
                        for (int i = 0; i < n; i++) {
                                if (bFree[i]) {
                                        lv[i] = 0L;
                                }
                        }

                        for (int i = 0; i < 2 * n; i++) {
                                long minDist = Long.MAX_VALUE;
                                int minIndex = -1;
                                for (int v = 0; v < 2 * n; v++) {
                                        if (lv[v] < minDist && !finalDist[v]) {
                                                minDist = lv[v];
                                                minIndex = v;
                                        }
                                }
                                if (minIndex == -1) {
                                        break;
                                }
                                finalDist[minIndex] = true;

                                if (minIndex < n) {
                                        // Lazily expand and prune supply row minIndex only upon first visit
                                        ensureSupplyRowExpanded(minIndex, legacyPrunedAB);
                                        int[] nbrs = adjB[minIndex];
                                        long[] costs = costB[minIndex];
                                        int[] caps = capBA[minIndex];
                                        long baseDist = lv[minIndex] + 1L - y[minIndex];
                                        for (int eIdx = 0; eIdx < nbrs.length; eIdx++) {
                                                if (caps[eIdx] > 0) {
                                                        int a = nbrs[eIdx];
                                                        int aIndex = a + n;
                                                        long newDist = baseDist + costs[eIdx] - y[aIndex];
                                                        if (newDist < lv[aIndex]) {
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
                                        IntList rNbrs = revAdjA[a];
                                        LongList rCosts = revCostA[a];
                                        IntList rCaps = revCapA[a];
                                        long baseDist = lv[minIndex] + y[minIndex];
                                        for (int rIdx = 0; rIdx < rNbrs.size; rIdx++) {
                                                if (rCaps.data[rIdx] > 0) {
                                                        int b = rNbrs.data[rIdx];
                                                        long newDist = baseDist + y[b] - rCosts.data[rIdx];
                                                        if (newDist < lv[b]) {
                                                                lv[b] = newDist;
                                                        }
                                                }
                                        }
                                }
                        }

                        // If pruning disconnected all remaining free B vertices from all free A vertices,
                        // no further feasible augmenting paths exist for this guess.
                        if (distAF == Long.MAX_VALUE) {
                                break;
                        }

                        for (int i = 0; i < lv.length; i++) {
                                if (lv[i] < distAF) {
                                        long delta = distAF - lv[i];
                                        if (i < n) {
                                                y[i] += delta;
                                        } else {
                                                y[i] -= delta;
                                        }
                                }
                        }

                        Arrays.fill(vertexVisited, -1);

                        for (int vertex = 0; vertex < n; vertex++) {
                                if (bFree[vertex]) {
                                        ensureSupplyRowExpanded(vertex, legacyPrunedAB);
                                        while (deficiencyB[vertex] > 0 && vertexVisited[vertex] < adjB[vertex].length - 1) {
                                                ArrayList<Integer> ap = findAP(vertex, legacyPrunedAB);
                                                if (ap.isEmpty()) {
                                                        break;
                                                }
                                                APLengths += ap.size() - 1;

                                                int beta = Integer.min(deficiencyB[ap.get(0)], deficiencyA[ap.get(ap.size() - 1) - n]);
                                                for (int j = 0; j < ap.size() - 1; j++) {
                                                        int u = ap.get(j);
                                                        int eIdx = pathEdgeIdx.get(j);
                                                        if (u >= n) {
                                                                beta = Integer.min(beta, revCapA[u - n].data[eIdx]);
                                                        } else {
                                                                beta = Integer.min(beta, capBA[u][eIdx]);
                                                        }
                                                }

                                                ArrayList<Long> temp = new ArrayList<Long>();
                                                temp.add((long) iterations);
                                                temp.add((long) (ap.size() - 1));
                                                temp.add((long) beta);

                                                long APnetcost = 0L;
                                                for (int j = 0; j < ap.size() - 1; j++) {
                                                        int u = ap.get(j);
                                                        int v = ap.get(j + 1);
                                                        int eIdx = pathEdgeIdx.get(j);
                                                        if (u >= n) {
                                                                int a = u - n;
                                                                int fwdIdx = revFwdIdxA[a].data[eIdx];
                                                                revCapA[a].data[eIdx] -= beta;
                                                                capBA[v][fwdIdx] += beta;
                                                                if (revCapA[a].data[eIdx] > 0) {
                                                                        vertexVisited[u] = eIdx - 1;
                                                                }
                                                                APnetcost -= revCostA[a].data[eIdx] * (long) beta;
                                                        } else {
                                                                int a = v - n;
                                                                capBA[u][eIdx] -= beta;
                                                                int rIdx = revIdxB[u][eIdx];
                                                                if (rIdx == -1) {
                                                                        rIdx = revAdjA[a].size;
                                                                        revIdxB[u][eIdx] = rIdx;
                                                                        revAdjA[a].add(u);
                                                                        revCostA[a].add(costB[u][eIdx]);
                                                                        revCapA[a].add(beta);
                                                                        revFwdIdxA[a].add(eIdx);
                                                                } else {
                                                                        revCapA[a].data[rIdx] += beta;
                                                                }
                                                                if (capBA[u][eIdx] > 0) {
                                                                        vertexVisited[u] = eIdx - 1;
                                                                }
                                                                APnetcost += costB[u][eIdx] * (long) beta;
                                                        }
                                                }

                                                temp.add(APnetcost);
                                                temp.add(y[ap.get(0)]);
                                                temp.add((long) ap.get(0));
                                                temp.add(distAF);
                                                APinfo.add(temp);
                                                if (recordPlan) {
                                                        int[] rec = new int[ap.size() + 1];
                                                        rec[0] = beta;
                                                        for (int j = 0; j < ap.size(); j++) {
                                                                rec[j + 1] = ap.get(j);
                                                        }
                                                        apPaths.add(rec);
                                                }

                                                curTransposed += (long) beta;
                                                curCost += APnetcost;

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

                timeTaken = System.currentTimeMillis() - startTime;
        }

        public ArrayList<Integer> findAP(int start, boolean[][] legacyPrunedAB) {
                numAPCalls++;
                path.clear();
                pathEdgeIdx.clear();
                path.add(start);
                while (!path.isEmpty()) {
                        int end = path.get(path.size() - 1);
                        if (end >= n && aFree[end - n]) {
                                return path;
                        }
                        boolean backtrack = true;
                        int startIdx = vertexVisited[end] + 1;
                        if (end < n) {
                                ensureSupplyRowExpanded(end, legacyPrunedAB);
                                int[] nbrs = adjB[end];
                                long[] costs = costB[end];
                                int[] caps = capBA[end];
                                long yB = y[end];
                                for (int eIdx = startIdx; eIdx < nbrs.length; eIdx++) {
                                        vertexVisited[end] = eIdx;
                                        if (caps[eIdx] > 0) {
                                                int a = nbrs[eIdx];
                                                if (costs[eIdx] + 1L - yB - y[a + n] == 0L) {
                                                        backtrack = false;
                                                        path.add(a + n);
                                                        pathEdgeIdx.add(eIdx);
                                                        break;
                                                }
                                        }
                                }
                        } else {
                                int a = end - n;
                                IntList rNbrs = revAdjA[a];
                                LongList rCosts = revCostA[a];
                                IntList rCaps = revCapA[a];
                                long yA = y[end];
                                for (int rIdx = startIdx; rIdx < rNbrs.size; rIdx++) {
                                        vertexVisited[end] = rIdx;
                                        if (rCaps.data[rIdx] > 0) {
                                                int b = rNbrs.data[rIdx];
                                                if (yA + y[b] == rCosts.data[rIdx]) {
                                                        backtrack = false;
                                                        path.add(b);
                                                        pathEdgeIdx.add(rIdx);
                                                        break;
                                                }
                                        }
                                }
                        }
                        if (backtrack) {
                                path.remove(path.size() - 1);
                                if (!pathEdgeIdx.isEmpty()) {
                                        pathEdgeIdx.remove(pathEdgeIdx.size() - 1);
                                }
                        }
                }
                return path;
        }

        static boolean[][] transposeBool(boolean[][] mat) {
            if (mat == null) return null;
            int rows = mat.length;
            int cols = rows > 0 ? mat[0].length : 0;
            boolean[][] out = new boolean[cols][rows];
            for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                            out[j][i] = mat[i][j];
                    }
            }
            return out;
    }

    static boolean any(boolean[] free) {
                for (int i = 0; i < free.length; i++) {
                        if (free[i]) {
                                return true;
                        }
                }
                return false;
        }
}
