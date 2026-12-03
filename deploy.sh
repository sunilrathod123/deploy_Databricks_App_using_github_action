
#!/bin/bash

set -euo pipefail

TARGET="${TARGET:-dev}"
APP_RESOURCE="veeva_app"
APP_NAME="veeva-quality-assistant-${TARGET}"

echo "Deploying ${APP_NAME}"

# Validate
databricks bundle validate -t "$TARGET"

# Deploy
databricks bundle deploy -t "$TARGET"

# Start application
databricks bundle run "$APP_RESOURCE" -t "$TARGET"

# Verify application state
for i in $(seq 1 20); do

    STATE=$(databricks apps get "$APP_NAME" --output json | jq -r '.app_status.state // empty')

    echo "App State: $STATE"

    if [ "$STATE" = "RUNNING" ]; then
        echo "${APP_NAME} is RUNNING!"
        exit 0
    fi

    sleep 15
done

echo "Application failed to reach RUNNING state"
exit 1
