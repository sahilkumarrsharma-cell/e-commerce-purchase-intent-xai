# AWS deployment outline

The images are designed for Amazon ECR and ECS (Fargate or EC2). This guide only builds and pushes
images; ECS networking, IAM, secrets, TLS, logging, and capacity must be configured for the target
account. No cloud resources are provisioned by this project.

Copy `.env.example` to `.env`, set `AWS_REGION` and `AWS_ACCOUNT_ID`, and authenticate:

```bash
export AWS_REGION=us-east-1
export AWS_ACCOUNT_ID=123456789012
export ECR_REPOSITORY=purchase-intent-xai
export REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"

aws ecr describe-repositories --repository-names "$ECR_REPOSITORY" \
  --region "$AWS_REGION" >/dev/null \
  || aws ecr create-repository --repository-name "$ECR_REPOSITORY" --region "$AWS_REGION"

docker build --file docker/Dockerfile.api --tag "${ECR_REPOSITORY}-api:latest" .
docker build --file docker/Dockerfile.dashboard --tag "${ECR_REPOSITORY}-dashboard:latest" .

docker tag "${ECR_REPOSITORY}-api:latest" "$REGISTRY/${ECR_REPOSITORY}-api:latest"
docker tag "${ECR_REPOSITORY}-dashboard:latest" "$REGISTRY/${ECR_REPOSITORY}-dashboard:latest"
docker push "$REGISTRY/${ECR_REPOSITORY}-api:latest"
docker push "$REGISTRY/${ECR_REPOSITORY}-dashboard:latest"
```

In ECS, deploy the API as an internal service first, enable its `/health` container health check,
then configure the dashboard task with `API_BASE_URL` pointing to the API service. An ALB can expose
the dashboard; restrict `/docs` and scoring access as appropriate. Use task execution/task roles,
CloudWatch logs, security groups, private subnets where practical, and AWS Secrets Manager or
Parameter Store for secrets. Avoid public, unauthenticated prediction endpoints.

For EC2, run Docker Compose only behind an appropriately secured reverse proxy. Set resource limits
and persistent log handling; do not put credentials in the Compose file or images.
