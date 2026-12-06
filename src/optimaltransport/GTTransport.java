/*
================================================================================
FILE: src/optimaltransport/GTTransport.java
PURPOSE:
  64-bit long-integer implementation of the Gabow-Tarjan scaling min-cost partial matching solver with optional threshold-based cost-matrix pruning for candidate threshold guesses.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - None (leaf module)

REFERENCED BY (Internal files that import/call/reference this file):
  - src/optimaltransport/Mapping.java

ENTRY POINT / MAIN API:
  GTTransport(int n, long[] supplyA, long[] demandB, long[][] cost, long maxAllowedCost, boolean enablePruning) / boolean solve(long targetFlow) -> Solves min-cost partial bipartite matching under 64-bit integer arithmetic.
================================================================================
*/

package optimaltransport;

import java.util.ArrayList;
import java.util.Arrays;

public class GTTransport {
        private long[][] CBA;
        private long[][] CAB;
        private boolean[][] prunedBA;
        private boolean[][] prunedAB;

        private int totalCapacity;
        private long[] y;
        private int[][] capacityAB;
        private int[][] capacityBA;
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

        private int[][] finalCapacity;
        private int[] stopStep = new int[6];
        private int[] logRatio;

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

        public double timeTakenAugmentInSeconds() {
                return (double)timeTakenAugment / 1E9;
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

        public ArrayList<int[]> getDefInfo(){
                return defInfo;
        }

        public ArrayList<long[]> getDualInfo(){
                return dualInfo;
        }

        public int totalCapacity(){
                return totalCapacity;
        }

        public int[] getStopStep(){
                return stopStep;
        }

        public long[] getY(){
                return y;
        }

        @Override
        public String toString() {
                return "GTTransport [timeTaken=" + timeTaken + ", iterations=" + iterations + ", APLengths=" + APLengths + "]";
        }

        public GTTransport(long[][] C, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check) {
                this(C, null, supplies, demands, n, max_iters, s1, s2, p, check);
        }

        public GTTransport(long[][] C, boolean[][] prunedABIn, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check) {
                this(C, prunedABIn, supplies, demands, n, max_iters, s1, s2, p, check, false);
        }

        public GTTransport(long[][] C, boolean[][] prunedABIn, int[] supplies, int[] demands, int n, int max_iters, double s1, double s2, int p, boolean check, boolean recordPlan) {
                this.recordPlan = recordPlan;
                if (recordPlan) {
                        this.apPaths = new ArrayList<int[]>();
                }
                long startTime = System.currentTimeMillis();
                this.n = n;
                Long[] logPoint = new Long[6];
                logRatio = new int[]{55, 60, 75, 95, 98, 100};

                long totalCapacityLong = 0;
                long curTransposed = 0;
                long curCost = 0;
                for (int val : supplies) totalCapacityLong += Long.valueOf(val);
                this.totalCapacity = (int) totalCapacityLong;
                for (int i = 0; i < 6; i++) logPoint[i] = totalCapacityLong * Long.valueOf(logRatio[i]) / 100;

                CBA = transpose(C);
                CAB = C;

                if (prunedABIn != null) {
                        this.prunedAB = prunedABIn;
                        this.prunedBA = transposeBool(prunedABIn);
                } else {
                        this.prunedAB = new boolean[n][n];
                        this.prunedBA = new boolean[n][n];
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
                capacityAB = new int[n][n];
                capacityBA = new int[n][n];

                for (int i = 0; i < n; i++) {
                        for (int j = 0; j < n; j++) {
                                if (!prunedBA[i][j]) {
                                        capacityBA[i][j] = Math.min(deficiencyB[i], deficiencyA[j]);
                                }
                        }
                }

                path = new ArrayList<Integer>(2 * n);

                while (any(bFree) && (iterations < max_iters) && (!check || Math.pow((s1 - curTransposed) / s1, p) >= ((curCost * s2) / s1))) {
                        dualInfo.add(y.clone());
                        iterations++;

                        long[] lv = new long[2 * n];
                        long distAF = Long.MAX_VALUE;
                        boolean[] finalDist = new boolean[2 * n];
                        Arrays.fill(lv, Long.MAX_VALUE);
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
                                        for (int a = 0; a < n; a++) {
                                                if (!prunedBA[minIndex][a] && capacityBA[minIndex][a] > 0) {
                                                        int aIndex = a + n;
                                                        long newDist = lv[minIndex] + CBA[minIndex][a] + 1L - y[minIndex] - y[aIndex];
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
                                        for (int b = 0; b < n; b++) {
                                                if (!prunedAB[a][b] && capacityAB[a][b] > 0) {
                                                        long newDist = lv[minIndex] + y[a + n] + y[b] - CAB[a][b];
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
                                                ArrayList<Integer> ap = findAP(vertex);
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

                                                ArrayList<Long> temp = new ArrayList<Long>();
                                                temp.add((long) iterations);
                                                temp.add((long) (ap.size() - 1));
                                                temp.add((long) beta);

                                                long APnetcost = 0L;
                                                for (int j = 0; j < ap.size() - 1; j++) {
                                                        int u = ap.get(j);
                                                        int v = ap.get(j + 1);
                                                        if (u >= n) {
                                                                capacityAB[u - n][v] -= beta;
                                                                capacityBA[v][u - n] += beta;
                                                                if (capacityAB[u - n][v] > 0) {
                                                                        vertexVisited[u] = v - 1;
                                                                }
                                                                APnetcost -= CAB[u - n][v] * (long) beta;
                                                        } else {
                                                                capacityBA[u][v - n] -= beta;
                                                                capacityAB[v - n][u] += beta;
                                                                if (capacityBA[u][v - n] > 0) {
                                                                        vertexVisited[u] = v - 1;
                                                                }
                                                                APnetcost += CBA[u][v - n] * (long) beta;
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

                                                curTransposed += Long.valueOf(beta);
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

                finalCapacity = getCapacity(capacityAB, capacityBA, n);
                timeTaken = System.currentTimeMillis() - startTime;
        }

        private int[][] getCapacity(int[][] capacityAB, int[][] capacityBA, int n) {
                int[][] finalCapacity = new int[2 * n][2 * n];
                for (int i = 0; i < n; i++) {
                        for (int j = 0; j < n; j++) {
                                finalCapacity[i + n][j] = capacityAB[i][j];
                                finalCapacity[i][j + n] = capacityBA[i][j];
                        }
                }
                return finalCapacity;
        }

        public ArrayList<Integer> findAP(int start) {
                numAPCalls++;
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
                                        if (!prunedBA[end][a] && capacityBA[end][a] > 0 && CBA[end][a] + 1L - y[end] - y[a + n] == 0L) {
                                                backtrack = false;
                                                path.add(i);
                                                break;
                                        }
                                } else {
                                        int a = end - n;
                                        if (!prunedAB[a][i] && capacityAB[a][i] > 0 && y[a + n] + y[i] == CAB[a][i]) {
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

        static boolean any(boolean[] free) {
                for (int i = 0; i < free.length; i++) {
                        if (free[i]) {
                                return true;
                        }
                }
                return false;
        }

        public static long[][] transpose(long[][] matrix) {
                long[][] t = new long[matrix.length][matrix[0].length];
                for (int i = 0; i < matrix.length; i++) {
                        for (int j = 0; j < matrix[0].length; j++) {
                                t[j][i] = matrix[i][j];
                        }
                }
                return t;
        }

        public static boolean[][] transposeBool(boolean[][] matrix) {
                boolean[][] t = new boolean[matrix.length][matrix[0].length];
                for (int i = 0; i < matrix.length; i++) {
                        for (int j = 0; j < matrix[0].length; j++) {
                                t[j][i] = matrix[i][j];
                        }
                }
                return t;
        }
}
