package Others;
/**
 * 
 */


import java.util.ArrayList;
import java.util.List;
import java.util.ArrayDeque;
import com.yahoo.labs.samoa.instances.Instance;
import moa.core.DoubleVector;
import java.io.Serializable;

/**
 * @author hd168
 *
 */
public class DuEvaluateModel implements Serializable{
	
	protected int instanceSize;
    protected int conceptPosition;
    protected boolean slideWindow;
    protected int slideWindowSize;
    
    protected int count;
    protected int correctTimes;
    protected int numOfExamplesReceived;
    
    protected List<Double> evaAccuracy;
    protected List<Double> evaSlideAccuracy;
    private ArrayDeque<Boolean> window;
    
	protected double tp = 0.0;
	protected double fn = 0.0;
	protected double fp = 0.0;
	protected double tn = 0.0;
	protected double g_mean = 0.0;
    
    public DuEvaluateModel() {
    	
    }
    
    
    public void evaluateInitialize(int conceptPosition, boolean slideWindow, int slideWindowSize) {
        if (slideWindow ? slideWindowSize <= 0 : conceptPosition <= 0) {
            throw new IllegalArgumentException("Window or concept length must be positive");
        }
        tp = tn = fp = fn = g_mean = 0;
		this.conceptPosition = conceptPosition;
		this.slideWindow = slideWindow;
		this.slideWindowSize = slideWindowSize;
		
		this.count = 0;
		this.correctTimes = 0;
		this.numOfExamplesReceived = 0;
		this.evaAccuracy = new ArrayList<Double>();
		this.evaSlideAccuracy = new ArrayList<Double>();
		this.window = new ArrayDeque<>();
	}

    
    public void evaluation(Instance inst, DoubleVector prediction) {
    	this.numOfExamplesReceived++;
    	//Calculate G-Mean
    	//this.evaluationWithGMean(inst, prediction);
    	//++++++++=
    	if(this.slideWindow)
    		this.evaluationWithSlideWindow(inst, prediction);
    	else
    		this.evaluationWithAccuracy(inst, prediction);
    }
    
    protected void evaluationWithGMean(Instance inst, DoubleVector prediction) {
    	if(inst.classValue() == 0.0) {
    		if(prediction.maxIndex() == (int)inst.classValue())
    			this.tp++;
    		else
    			this.fn++;
    		
    	}else {
    		if(prediction.maxIndex() == (int)inst.classValue())
    			this.tn++;
    		else
    			this.fp++; 		
    	}
    	
    	this.g_mean = Math.sqrt((tp/(tp+fn))*(tn/(tn+fp)));

    }
    
    protected void evaluationWithAccuracy(Instance inst, DoubleVector prediction) {
        // Keep the final observation in its concept. Only the next observation resets.
        if (count == conceptPosition) {
            correctTimes = 0;
            count = 0;
        }
        count++;
        if (prediction.maxIndex() == (int)inst.classValue()) correctTimes++;
        evaAccuracy.add((double)correctTimes / count);
    }

    protected void evaluationWithSlideWindow(Instance inst, DoubleVector prediction) {
        if (window.size() == slideWindowSize && window.removeFirst()) correctTimes--;
        boolean hit = prediction.maxIndex() == (int)inst.classValue();
        window.addLast(hit);
        if (hit) correctTimes++;
        evaSlideAccuracy.add((double)correctTimes / window.size());
    }

    public List<Double> getResults(){
    	if(this.slideWindow)
    		return this.getEvaSlideAccuracy();
    	else
    		return this.getEvaAccuracy();
    }
    
    public double getGMean() {
    	return this.g_mean;
    }
    
    public List<Double> getEvaAccuracy(){
    	return this.evaAccuracy;
    }
    
    public List<Double> getEvaSlideAccuracy(){
    	return this.evaSlideAccuracy;
    }
    
    public int getNumOfExamplesReceived() {
    	return this.numOfExamplesReceived;
    }
    
    public void addNumOfExamplesReceived() {
    	this.numOfExamplesReceived++;
    }
    
    public double[] getMeasurement() {
        List<Double> accuracy = getResults();
        int n = accuracy.size();
        if (n == 0) throw new IllegalStateException("No observations to evaluate");
        double mean = accuracy.stream().mapToDouble(Double::doubleValue).average().orElseThrow();
        double ss = 0.0;
        for (double x : accuracy) ss += (x - mean) * (x - mean);
        return new double[]{mean, n == 1 ? 0.0 : Math.sqrt(ss / (n - 1))};
    }
}
