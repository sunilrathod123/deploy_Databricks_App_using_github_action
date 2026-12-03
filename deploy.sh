
#!/bin/bash

# =====================================================
# VEEVA QUALITY ASSISTANT - DEPLOYMENT SCRIPT
# =====================================================

set -euo pipefail

TARGET="${TARGET:-prod}"
APP_RESOURCE="veeva_app"
APP_NAME="veeva-quality-assistant-${TARGET}"

echo "======================================"
echo "VEEVA QUALITY ASSISTANT DEPLOYMENT"
echo "Target: ${TARGET}"
echo "App: ${APP_NAME}"
echo "======================================"

# Step 1: Validate
echo "Step 1: Validating Asset Bundle..."

databricks bundle validate --target "$TARGET"

# Step 2: Deploy
echo "Step 2: Deploying Asset Bundle..."

databricks bundle deploy --target "$TARGET"

# Step 3: Start / Restart application
echo "Step 3: Starting Databricks App..."

databricks bundle run "$APP_RESOURCE" --target "$TARGET"

# Step 4: Health check
echo "Step 4: Checking application status..."

for i in $(seq 1 20); do

    STATE=$(databricks apps get "$APP_NAME" --output json | jq -r '.app_status.state // empty')

    echo "Attempt $i/20 : App State = $STATE"

    if [ "$STATE" = "RUNNING" ]; then
        echo "======================================"
        echo "Deployment Successful!"
        echo "Application is RUNNING."
        echo "======================================"
        exit 0
    fi

    sleep 15

done

echo "ERROR: Application did not reach RUNNING state."
exit 1
