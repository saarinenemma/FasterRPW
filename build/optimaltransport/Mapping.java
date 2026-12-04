package optimaltransport;

import java.util.Arrays;
import java.util.ArrayList;
import java.util.Scanner;
import java.io.File;
import java.io.FileNotFoundException;
import java.lang.reflect.Array;

public class Mapping {
	private long startTime;

	/**
	 * Computes an additive approximation of the optimal transport between two discrete probability distributions, A and B, 
	 * using the Gabow-Tarjan transportation problem algorithm as a subroutine.
	 * We say that the set A contains the 'demand' vertices and the set B contains the 'supply' vertices.
	 * @param n : The number of supply and demand vertices, i.e., n = |A| = |B|.
	 * @param supplies : The probability distribution associated with the supply locations. 
	 * @param demands : The probability distribution associated with the supply locations. 
	 * Requirements: Both supplies and demands must be size n and sum to 1.
	 * @param C : An n x n cost matrix, where C[i][j] gives the cost of transporting 1 unit of mass from the ith demand vertex
	 * to the jth supply vertex.
	 * 
	 * Computes a transport plan with additive error at most delta away from the optimal and stores the transport in the
	 * 'flow' variable, which can be retieved afterwards using the 'getFlow()' method.
	 */
	public Mapping(int n, double[] supplies, double[] demands, double[][] C, double delta, double s1, double s2, int max_iters, boolean check, int p) {
		startTime = System.currentTimeMillis();
		
		//Convert the inputs into an instance of the transportation problem with integer supplies, demands, and costs.
		int[] scaledDemands = new int[n];
		int[] scaledSupplies = new int[n];
		int[][] scaledC = new int[n][n];
		int maxSafeCost = Integer.MAX_VALUE / 4; // 536,870,911 — prevents overflow in GT slack/dual sums
		for (int i = 0; i < n; i++) {
		    for (int j = 0; j < n; j++) {
		        double rawScaled = Math.ceil(C[i][j] / s2);
		        scaledC[i][j] = (rawScaled >= maxSafeCost) ? maxSafeCost : (int) rawScaled;
		    }
			scaledDemands[i] = (int)(Math.ceil(demands[i] * s1));
			scaledSupplies[i] = (int)(supplies[i] * s1);
		}
	
		//Call the main Gabow-Tarjan algorithm routine to solve the scaled instance.
		//Returns a maximum-size transport plan additive error at most sum(scaledSupplies).
		GTTransport gt = new GTTransport(scaledC, scaledSupplies, scaledDemands, n, max_iters, s1, s2, p, check);
		
		//Record the efficiency-related results of the main routine
		this.iterations = gt.getIterations();
		this.APLengths = gt.APLengths();
		this.mainRoutineTimeInSeconds = gt.timeTakenInSeconds();
		this.timeTakenAugment = gt.timeTakenAugmentInSeconds();
		this.APinfo = gt.getAPinfo();
		this.totalScaledCapacity = gt.totalCapacity();
		this.stopStep = gt.getStopStep();
		// this.flowLog = new ArrayList<double[][]>();
		// this.dualLog = new ArrayList<double[]>();
		// this.massDeficiencyLog = new ArrayList<double[]>();
		this.oriDual = gt.getY();
		this.defLog = new ArrayList<double[]>();
		this.dualInfo = gt.getDualInfo();

		//Convert scaled flow 
		// ArrayList<int[][]> tempflowLog = gt.getCapacityLog();
		// for (int[][] tempScaledFlow : tempflowLog) {
		// 	double[][] tempflow = new double[n][n];
		// 	for (int i = 0; i < n; i++) {
		// 		for (int j = 0; j < n; j++) {
		// 			tempflow[i][j] = tempScaledFlow[i + n][j] / (n * alpha); 
		// 		}
		// 	}
		// 	flowLog.add(tempflow);
		// }
		//Convert scaled dual
		// ArrayList<int[]> tempDualLog = gt.getYLog();
		// for(int[] tempScaledY: tempDualLog){
		// 	double[] tempDual = new double[2*n];
		// 	for(int i = 0; i < tempDual.length; i++){
		// 		tempDual[i] = tempScaledY[i]/alpha;
		// 	}
		// 	dualLog.add(tempDual);
		// }
		//Convert scaled mass deficiency
		// ArrayList<int[]> tempMassDeficiency = gt.getDeficiencyLog();
		// for(int[] tempScaledDeficiency : tempMassDeficiency){
		// 	double[] tempDeficiency = new double[2*n];
		// 	for(int i = 0; i < tempDeficiency.length; i++){
		// 		tempDeficiency[i] = tempScaledDeficiency[i] / (n * alpha);
		// 	}
		// 	massDeficiencyLog.add(tempDeficiency);
		// }

		//Convert scaled mass deficiency
		ArrayList<int[]> temAllDef = gt.getDefInfo();
		for(int[] tempScaledDef : temAllDef){
			double[] tempDef = new double[2*n];
			for(int i = 0; i < tempDef.length; i++){
				tempDef[i] = tempScaledDef[i] / (s1);
			}
			defLog.add(tempDef);
		}

		//Get the solution for the scaled instance.
		int[][] scaledFlow = gt.getSolution();
	
		flow = new double[n][n];
		
		//Scale back flows and compute residual (leftover) supplies and demands.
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
		
//		if (check) {
//		
//    		//Push back some flow incoming to demand constraints that are violated.
//    		for (int j = 0; j < n; j++) {
//    			for (int i = 0; residualDemand[j] < 0 && i < n; i++) {
//    				double reduction = Double.min(-residualDemand[j], flow[j][i]);
//    				flow[j][i] -= reduction;
//    				residualDemand[j] += reduction;
//    				residualSupply[i] += reduction;
//    			}
//    		}
//    		
//    		//Arbitrarily match the remaining supplies
//    		for (int i = 0; i < n; i++) {
//    			for (int j = 0; residualSupply[i] > 0 && j < n; j++) {
//    				double increase = Double.min(residualSupply[i], residualDemand[j]);
//    				flow[j][i] += increase;
//    				residualDemand[j] -= increase;
//    				residualSupply[i] -= increase;
//    			}
//    		}
//		}
		
		this.totalCost = 0;
		this.totalPushedFlow = 0;
		for (int i = 0; i < n; i++) {
			for (int j = 0; j < n; j++) {
				totalCost += flow[i][j] * C[i][j];
				totalPushedFlow += flow[i][j];
			}
		}
		
		timeTaken = (System.currentTimeMillis() - startTime)/1000.;
	}
	
	//A method that can be called to verify the contents of the produced flow to ensure it is feasible.
	public void verifyFlow(double[] supplies, double[] demands, double[][] flow) {	
		int n = supplies.length;
		for (int i = 0; i < n; i++) {
			double sumB = 0;//sum for flow outgoing from supply vertex i
			double sumA = 0;//sum for flow incoming to demand vertex i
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
	
	public double getMainRoutineTimeInSeconds() {
		return mainRoutineTimeInSeconds;
	}

	private double[][] flow;
	private double totalCost;
	private double totalPushedFlow;
	private double timeTaken;
	private double timeTakenAugment;
	private int iterations;
	private int APLengths;
	private long[][] APinfo;
	private int totalScaledCapacity;
	private int[] stopStep;
	private int[] oriDual;
	// private ArrayList<double[][]> flowLog;
	// private ArrayList<double[]> dualLog;
	// private ArrayList<double[]> massDeficiencyLog;
	private ArrayList<double[]> defLog;
	private ArrayList<int[]> dualInfo;
	private double alpha;
	

	public double[][] getFlow() {
		return flow;
	}


	public double getTotalCost() {
		return totalCost;
	}

	public double[] getDual(){
		double[] dual = new double[oriDual.length];
		for(int i = 0; i < oriDual.length; i++){
			dual[i] = oriDual[i]/alpha;
		}
		return dual;
	}

	public double getAlpha(){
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

	public double[][] getDefLog(){
		double[][] res = new double[defLog.size()][defLog.get(0).length];
		for(int i = 0; i < defLog.size(); i++){
			res[i] = defLog.get(i);
		}
		return res;
	}

	public int getTotalScaledCapacity(){
		return totalScaledCapacity;
	}

	// public double[][] getFlowLog(int idx){
	// 	return flowLog.get(idx);
	// }

	// public double[] getDualLog(int idx){
	// 	return dualLog.get(idx);
	// }

	public int[] getDual(int idx){
		return dualInfo.get(idx);
	}

	// public double[] getMassDeficiency(int idx){
	// 	return massDeficiencyLog.get(idx);
	// }

	public int[] getStopStep(){
		return stopStep;
	}
}
