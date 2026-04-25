package com.winequality;

import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.tuning.CrossValidator;
import org.apache.spark.ml.tuning.CrossValidatorModel;
import org.apache.spark.ml.tuning.ParamGridBuilder;
import org.apache.spark.ml.param.ParamMap;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import java.io.IOException;

/**
 * WineModelTrainer
 *
 * Trains a wine quality prediction model in PARALLEL on 4 EC2 instances using
 * Apache Spark MLlib (RandomForestClassifier).
 *
 * Run on EMR/EC2 cluster with:
 * spark-submit --class com.winequality.WineModelTrainer \
 * --master yarn --deploy-mode cluster \
 * --num-executors 4 \
 * wine-quality-prediction-1.0-SNAPSHOT.jar \
 * s3://your-bucket/TrainingDataset.csv \
 * s3://your-bucket/ValidationDataset.csv \
 * s3://your-bucket/wine-model
 */
public class WineModelTrainer {

    // Column names matching the CSV (semicolon-delimited, quoted headers)
    private static final String[] FEATURE_COLS = {
            "fixed_acidity", "volatile_acidity", "citric_acid",
            "residual_sugar", "chlorides", "free_sulfur_dioxide",
            "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol"
    };
    private static final String LABEL_COL = "quality";
    private static final String FEATURES = "features";

    public static void main(String[] args) throws IOException {
        if (args.length < 3) {
            System.err.println("Usage: WineModelTrainer <trainingDataPath> <validationDataPath> <modelOutputPath>");
            System.exit(1);
        }

        String trainingPath = args[0];
        String validationPath = args[1];
        String modelOutputPath = args[2];

        // ── Spark Session ──────────────────────────────────────────────────────
        SparkSession spark = SparkSession.builder()
                .appName("WineQualityTrainer")
                // When running locally for testing, uncomment the line below:
                // .master("local[*]")
                .getOrCreate();

        spark.sparkContext().setLogLevel("WARN");

        System.out.println("=== Wine Quality Model Trainer ===");
        System.out.println("Training data  : " + trainingPath);
        System.out.println("Validation data: " + validationPath);
        System.out.println("Model output   : " + modelOutputPath);

        // ── Load and parse datasets ────────────────────────────────────────────
        Dataset<Row> trainingRaw = loadData(spark, trainingPath);
        Dataset<Row> validationRaw = loadData(spark, validationPath);

        System.out.println("Training rows  : " + trainingRaw.count());
        System.out.println("Validation rows: " + validationRaw.count());

        // ── Feature Assembly ──────────────────────────────────────────────────
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(FEATURE_COLS)
                .setOutputCol(FEATURES);

        // ── Classifier ────────────────────────────────────────────────────────
        // RandomForest gives best F1 for wine quality; supports 10 classes out-of-box.
        RandomForestClassifier rf = new RandomForestClassifier()
                .setLabelCol(LABEL_COL)
                .setFeaturesCol(FEATURES)
                .setNumTrees(100)
                .setMaxDepth(10)
                .setSeed(42L);

        // ── Pipeline ──────────────────────────────────────────────────────────
        Pipeline pipeline = new Pipeline()
                .setStages(new PipelineStage[] { assembler, rf });

        // ── Hyperparameter Grid ───────────────────────────────────────────────
        ParamMap[] paramGrid = new ParamGridBuilder()
                .addGrid(rf.numTrees(), new int[] { 50, 100, 150 })
                .addGrid(rf.maxDepth(), new int[] { 8, 10, 12 })
                .build();

        // ── Evaluator ─────────────────────────────────────────────────────────
        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol(LABEL_COL)
                .setPredictionCol("prediction")
                .setMetricName("f1");

        // ── Cross-Validation (distributes work across all 4 executors) ─────────
        CrossValidator cv = new CrossValidator()
                .setEstimator(pipeline)
                .setEvaluator(evaluator)
                .setEstimatorParamMaps(paramGrid)
                .setNumFolds(3) // 3-fold CV → 9 models trained in parallel
                .setParallelism(4); // match number of EC2 instances

        System.out.println("Starting cross-validation training...");
        CrossValidatorModel cvModel = cv.fit(trainingRaw);
        System.out.println("Training complete.");

        // ── Evaluate on Validation Set ─────────────────────────────────────────
        Dataset<Row> valPredictions = cvModel.transform(validationRaw);
        double validationF1 = evaluator.evaluate(valPredictions);
        System.out.printf("Validation F1 Score: %.4f%n", validationF1);

        // Print per-quality distribution for debugging
        System.out.println("Prediction distribution:");
        valPredictions.groupBy("prediction").count().orderBy("prediction").show();
        System.out.println("Actual distribution:");
        valPredictions.groupBy(LABEL_COL).count().orderBy(LABEL_COL).show();

        // ── Save best model ────────────────────────────────────────────────────
        PipelineModel bestModel = (PipelineModel) cvModel.bestModel();
        bestModel.write().overwrite().save(modelOutputPath);
        System.out.println("Best model saved to: " + modelOutputPath);

        spark.stop();
    }

    /**
     * Loads a semicolon-delimited CSV with quoted column headers into a Spark
     * Dataset.
     * Handles the unusual quoting in the provided CSVs.
     */
    public static Dataset<Row> loadData(SparkSession spark, String path) {
        // Read raw with Spark CSV reader
        Dataset<Row> raw = spark.read()
                .option("header", "true")
                .option("sep", ";")
                .option("quote", "\"")
                .option("inferSchema", "true")
                .csv(path);

        // Rename columns: strip extra quotes and replace spaces with underscores
        Dataset<Row> renamed = raw;
        for (String col : raw.columns()) {
            String clean = col.replaceAll("\"", "").trim().replace(" ", "_");
            renamed = renamed.withColumnRenamed(col, clean);
        }
        return renamed;
    }
}