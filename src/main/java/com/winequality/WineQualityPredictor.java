package com.winequality;

import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

/**
 * WineQualityPredictor
 *
 * Loads a saved PipelineModel and predicts wine quality on a test dataset.
 * Outputs F1 score to stdout.
 *
 * Usage (without Docker):
 * spark-submit --class com.winequality.WineQualityPredictor \
 * --master local[*] \
 * wine-quality-prediction-1.0-SNAPSHOT.jar \
 * <testDataPath> <modelPath>
 *
 * Usage (with Docker):
 * docker run -v /path/to/data:/data \
 * yourdockerhubuser/wine-quality-prediction \
 * /data/TestDataset.csv /data/wine-model
 */
public class WineQualityPredictor {

    private static final String LABEL_COL = "quality";

    public static void main(String[] args) {
        if (args.length < 2) {
            System.err.println("Usage: WineQualityPredictor <testDataPath> <modelPath>");
            System.exit(1);
        }

        String testDataPath = args[0];
        String modelPath = args[1];

        // ── Spark Session (single machine) ────────────────────────────────────
        SparkSession spark = SparkSession.builder()
                .appName("WineQualityPredictor")
                .master("local[*]") // single EC2 instance → local mode
                .config("spark.driver.memory", "4g")
                .getOrCreate();

        spark.sparkContext().setLogLevel("WARN");

        System.out.println("=== Wine Quality Predictor ===");
        System.out.println("Test data : " + testDataPath);
        System.out.println("Model path: " + modelPath);

        // ── Load Test Data ─────────────────────────────────────────────────────
        Dataset<Row> testData = WineModelTrainer.loadData(spark, testDataPath);
        System.out.println("Test rows: " + testData.count());

        // ── Load Saved Model ──────────────────────────────────────────────────
        PipelineModel model = PipelineModel.load(modelPath);
        System.out.println("Model loaded from: " + modelPath);

        // ── Predict ───────────────────────────────────────────────────────────
        Dataset<Row> predictions = model.transform(testData);

        // ── Evaluate F1 ───────────────────────────────────────────────────────
        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol(LABEL_COL)
                .setPredictionCol("prediction")
                .setMetricName("f1");

        double f1 = evaluator.evaluate(predictions);

        // Print result prominently
        System.out.println("\n========================================");
        System.out.printf("  F1 Score: %.4f%n", f1);
        System.out.println("========================================\n");

        // Show sample predictions
        System.out.println("Sample predictions (actual vs predicted):");
        predictions.select(LABEL_COL, "prediction").show(20);

        spark.stop();
    }
}