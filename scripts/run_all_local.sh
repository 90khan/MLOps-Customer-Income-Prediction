#!/bin/bash
echo "🚀 Starting local MLOps pipeline..."

python src/data_generation.py
python src/feature_store.py
python src/model_training.py
python src/drift_monitoring.py
python src/register_and_promote.py
python src/pipeline.py

echo "✅ Pipeline completed successfully!"
