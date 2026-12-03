
#!/bin/bash

# =====================================================
# VEEVA QUALITY ASSISTANT - DEPLOYMENT SCRIPT
# =====================================================

set -e

TARGET="prod"
APP_RESOURCE="veeva_app"

echo "======================================"
echo "Starting Databricks App Deployment"
echo "Target: $TARGET"
echo "======================================"

# Step 1: Validate bundle
echo "Step 1: Validating Asset Bundle..."

databricks bundle validate -t "$TARGET"

# Step 2: Deploy bundle
echo "Step 2: Deploying Asset Bundle..."

databricks bundle deploy -t "$TARGET"

# Step 3: Deploy and start the app
echo "Step 3: Deploying and starting Databricks App..."

databricks bundle run "$APP_RESOURCE" -t "$TARGET"

echo "======================================"
echo "Deployment completed successfully!"
echo "======================================"
