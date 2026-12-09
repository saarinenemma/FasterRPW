/*
================================================================================
FILE: src/optimaltransport/Mapping.java
PURPOSE:
  Top-level Java entry point for the Faster-RPW algorithm. Dispatches candidate
  threshold guesses to GTTransport (with lazy per-vertex edge pruning and zero
  upfront n x n pruning/quantization scans) or GTTransportBigInt when the O(1)
  max-edge ratio bound exceeds LONG_EDGE_SAFE_LIMIT.

INTERNAL DEPENDENCIES (Files this file imports/refers to):
  - src/optimaltransport/GTTransport.java
  - src/optimaltransport/GTTransportBigInt.java

REFERENCED BY (Internal files that import/call/reference this file):
  - src/faster_rpw/solver.py
  - experiments/benchmark_icml_repro.py
  - experiments/benchmark_extended_suites.py
  - experiments/exp_p_scaling_limit.py
  - experiments/exp_dimension_scaling.py
  - experiments/exp_large_n_scaling.py
  - tests/test_and_audit.py
  - tests/test_rpw_stress_and_falsification.py
  - tests/test_lazy_pruning_guardrails.py

ENTRY POINT / MAIN API:
  Mapping(...) -> Executes Gabow-Tarjan scaling for a single guess using lazy
  per-edge cutoff filtering (C[a][b] <= maxAllowedCost) and O(1) BigInteger dispatch.
================================================================================
*/

package optimaltransport;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.util.ArrayList;

public class Mapping {
        private long startTime;

        // Safe ceiling for primitive 64-bit long edge weights so Dijkstra path sums
        // never overflow Long.MAX_VALUE (~9.22e18).
        private static final double LONG_EDGE_SAFE_LIMIT = 1.0e15;

        public Mapping(int n, double[] supplies, double[] demands, double[][] C, double delta, double s1, double s2, int max_iters, boolean check, int p) {
                this(n, supplies, demands, C, delta, s1, s2, max_iters, check, p, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, true, false, false);
        }

        public Mapping(int n, double[] supplies, double[] demands, double[][] C, double delta, double s1, double s2, int max_iters, boolean check, int p, double maxAllowedCost) {
                this(n, supplies, demands, C, delta, s1, s2, max_iters, check, p, maxAllowedCost, maxAllowedCost, true, false, false);
        }

        public Mapping(int n, double[] supplies, double[] demands, double[][] C, double delta, double s1, double s2, int max_iters, boolean check, int p, double maxAllowedCost, boolean allowBigInt) {
                this(n, supplies, demands, C, delta, s1, s2, max_iters, check, p, maxAllowedCost, maxAllowedCost, allowBigInt, false, false);
        }

        public Mapping(int n, double[] supplies, double[] demands, double[][] C, double delta, double s1, double s2, int max_iters, boolean check, int p, double maxAllowedCost, boolean allowBigInt, boolean recordPlan) {
                this(n, supplies, demands, C, delta, s1, s2, max_iters, check, p, maxAllowedCost, maxAllowedCost, allowBigInt, recordPlan, false);
        }

        public Mapping(
                int n,
                double[] supplies,
                double[] demands,
                double[][] C,
                double delta,
                double s1,
                double s2,
                int max_iters,
                boolean check,
                int p,
                double maxAllowedCost,
                double maxEdgeCostBound,
                boolean allowBigInt,
                boolean recordPlan,
                boolean collectTelemetry
        ) {
                this.s1Scale = s1;
                startTime = System.currentTimeMillis();

                int[] scaledDemands = new int[n];
                int[] scaledSupplies = new int[n];
                for (int i = 0; i < n; i++) {
                        scaledDemands[i] = (int) (Math.ceil(demands[i] * s1));
                        scaledSupplies[i] = (int) (supplies[i] * s1);
                }

                // O(1) BigInteger check:
                // - On pruned graphs, maxEdgeCostBound == maxAllowedCost, so any surviving edge
                //   satisfies C[a][b] / s2 <= maxAllowedCost / s2 (bounded by ceil(4p^2 n / delta^2)).
                // - On unpruned graphs, maxEdgeCostBound == max_{a,b} C[a][b] (or +Inf if unknown),
                //   switching to BigInteger as soon as any edge could exceed LONG_EDGE_SAFE_LIMIT.
                double effectiveUpperBound = Math.min(maxAllowedCost, maxEdgeCostBound);
                double maxUnprunedRatio = effectiveUpperBound / s2;
                boolean needBigInt = allowBigInt && (maxUnprunedRatio > LONG_EDGE_SAFE_LIMIT || Double.isInfinite(maxUnprunedRatio));
                this.usedBigInt = needBigInt;

                // Optional telemetry scan only when explicitly requested by caller
                if (collectTelemetry && !Double.isInfinite(maxAllowedCost)) {
                        long prunedEdgesCount = 0L;
                        for (int i = 0; i < n; i++) {
                                double[] row = C[i];
                                for (int j = 0; j < n; j++) {
                                        if (row[j] > maxAllowedCost) {
                                                prunedEdgesCount++;
                                        }
                                }
                        }
                        this.prunedCount = prunedEdgesCount;
                } else {
                        this.prunedCount = 0L;
                }

                int[][] scaledFlow = null;
                this.defLog = new ArrayList<double[]>();

                if (!needBigInt) {
                        // Pass C and maxAllowedCost directly to GTTransport; rows are expanded
                        // and quantized lazily only when Dijkstra visits a supply vertex.
                        GTTransport gt = new GTTransport(C, maxAllowedCost, scaledSupplies, scaledDemands, n, max_iters, s1, s2, p, check, recordPlan);
                        this.gtRef = gt;

                        this.iterations = gt.getIterations();
                        this.APLengths = gt.APLengths();
                        this.mainRoutineTimeInSeconds = gt.timeTakenInSeconds();
                        this.timeTakenAugment = gt.timeTakenAugmentInSeconds();
                        this.APinfo = gt.getAPinfo();
                        this.totalScaledCapacity = gt.totalCapacity();
                        this.stopStep = gt.getStopStep();
                        this.oriDual = gt.getY();
                        this.dualInfo = gt.getDualInfo();

                        ArrayList<int[]> temAllDef = gt.getDefInfo();
                        for (int[] tempScaledDef : temAllDef) {
                                double[] tempDef = new double[2 * n];
                                for (int i = 0; i < tempDef.length; i++) {
                                        tempDef[i] = tempScaledDef[i] / (s1);
                                }
                                defLog.add(tempDef);
                        }
                        if (recordPlan) {
                                scaledFlow = gt.getSolution();
                        }
                        this.APinfoDouble = null;
                } else {
                        boolean[][] pruned = new boolean[n][n];
                        BigInteger[][] scaledCBig = new BigInteger[n][n];
                        BigDecimal s2BD = BigDecimal.valueOf(s2);
                        for (int i = 0; i < n; i++) {
                                for (int j = 0; j < n; j++) {
                                        if (C[i][j] > maxAllowedCost) {
                                                pruned[i][j] = true;
                                                scaledCBig[i][j] = BigInteger.ZERO;
                                        } else {
                                                BigDecimal cBD = BigDecimal.valueOf(C[i][j]);
                                                scaledCBig[i][j] = cBD.divide(s2BD, 0, RoundingMode.CEILING).toBigInteger();
                                        }
                                }
                        }

                        GTTransportBigInt gtBig = new GTTransportBigInt(scaledCBig, pruned, scaledSupplies, scaledDemands, n, max_iters, s1, s2, p, check, recordPlan);
                        this.gtBigRef = gtBig;

                        this.iterations = gtBig.getIterations();
                        this.APLengths = gtBig.APLengths();
                        this.mainRoutineTimeInSeconds = gtBig.timeTakenInSeconds();
                        this.timeTakenAugment = 0.0;
                        this.APinfo = new long[0][0];
                        this.APinfoDouble = gtBig.getAPinfoDouble(s2 / s1);
                        this.totalScaledCapacity = gtBig.totalCapacity();
                        this.stopStep = gtBig.getStopStep();
                        this.oriDual = new long[0];
                        this.dualInfo = new ArrayList<long[]>();

                        ArrayList<int[]> temAllDef = gtBig.getDefInfo();
                        for (int[] tempScaledDef : temAllDef) {
                                double[] tempDef = new double[2 * n];
                                for (int i = 0; i < tempDef.length; i++) {
                                        tempDef[i] = tempScaledDef[i] / (s1);
                                }
                                defLog.add(tempDef);
                        }
                        if (recordPlan) {
                                scaledFlow = gtBig.getSolution();
                        }
                }

                if (recordPlan && scaledFlow != null) {
                        flow = new double[n][n];
                        double[] residualSupply = new double[n];
                        double[] residualDemand = new double[n];
                        for (int i = 0; i < n; i++) {
                                residualSupply[i] = supplies[i];
                                residualDemand[i] = demands[i];
                        }

                        for (int i = 0; i < n; i++) {
                                for (int j = 0; j < n; j++) {
                                        flow[i][j] = scaledFlow[i + n][j] / (s1);
                                        residualSupply[j] -= flow[i][j];
                                        residualDemand[i] -= flow[i][j];
                                }
                        }

                        this.totalCost = 0;
                        this.totalPushedFlow = 0;
                        for (int i = 0; i < n; i++) {
                                for (int j = 0; j < n; j++) {
                                        totalCost += flow[i][j] * C[i][j];
                                        totalPushedFlow += flow[i][j];
                                }
                        }
                }

                timeTaken = (System.currentTimeMillis() - startTime) / 1000.;
        }

        public void verifyFlow(double[] supplies, double[] demands, double[][] flow) {
                int n = supplies.length;
                for (int i = 0; i < n; i++) {
                        double sumB = 0;
                        double sumA = 0;
                        for (int j = 0; j < n; j++) {
                                sumB += flow[j][i];
                                sumA += flow[i][j];
                        }
                        double residualB = supplies[i] - sumB;
                        double residualA = demands[i] - sumA;
                        double threshold = 0.00001;
                        if (Math.abs(residualB) > threshold) {
                                System.err.println("Violation B: " + residualB + " at index " + i);
                        }
                        if (Math.abs(residualA) > threshold) {
                                System.err.println("Violation A: " + residualA + " at index " + i);
                        }
                }
        }

        private double mainRoutineTimeInSeconds;
        private double[][] flow;
        private double totalCost;
        private double totalPushedFlow;
        private double timeTaken;
        private double timeTakenAugment;
        private int iterations;
        private int APLengths;
        private long[][] APinfo;
        private double[][] APinfoDouble;
        private boolean usedBigInt;
        private long prunedCount;
        private int totalScaledCapacity;
        private int[] stopStep;
        private long[] oriDual;
        private ArrayList<double[]> defLog;
        private ArrayList<long[]> dualInfo;
        private double alpha;

        public boolean isUsedBigInt() {
                return usedBigInt;
        }

        public long getPrunedCount() {
                return prunedCount;
        }

        public double[][] getAPinfoDouble() {
                return APinfoDouble;
        }

        public double getMainRoutineTimeInSeconds() {
                return mainRoutineTimeInSeconds;
        }

        private double s1Scale;
        private GTTransport gtRef;
        private GTTransportBigInt gtBigRef;

        public double[][] getAPPathsUpTo(int apStep, double frac) {
                if (gtRef != null) {
                        return gtRef.getAPPathsUpTo(apStep, frac, s1Scale);
                }
                if (gtBigRef != null) {
                        return gtBigRef.getAPPathsUpTo(apStep, frac, s1Scale);
                }
                return new double[0][0];
        }

        public double[][] getFlowAtStep(int apStep, double frac) {
                if (gtRef != null) {
                        return gtRef.getFlowAtStep(apStep, frac, s1Scale);
                }
                if (gtBigRef != null) {
                        return gtBigRef.getFlowAtStep(apStep, frac, s1Scale);
                }
                return new double[0][0];
        }

        public double[][] getFlow() {
                return flow;
        }

        public double getTotalCost() {
                return totalCost;
        }

        public double[] getDual() {
                double[] dual = new double[oriDual.length];
                for (int i = 0; i < oriDual.length; i++) {
                        dual[i] = oriDual[i] / alpha;
                }
                return dual;
        }

        public double getAlpha() {
                return alpha;
        }

        public double getTimeTaken() {
                return timeTaken;
        }

        public int getIterations() {
                return iterations;
        }

        public double getTotalPushedFlow() {
                return totalPushedFlow;
        }

        public int getAPLengths() {
                return APLengths;
        }

        public double getTimeTakenAugment() {
                return timeTakenAugment;
        }

        public long[][] getAPinfo() {
                return APinfo;
        }

        public double[][] getDefLog() {
                double[][] res = new double[defLog.size()][defLog.get(0).length];
                for (int i = 0; i < defLog.size(); i++) {
                        res[i] = defLog.get(i);
                }
                return res;
        }

        public int getTotalScaledCapacity() {
                return totalScaledCapacity;
        }

        public long[] getDual(int idx) {
                return dualInfo.get(idx);
        }

        public int[] getStopStep() {
                return stopStep;
        }
}
