# Cloud Infrastructure Blueprint (AWS Reference)
# Provision S3 Medallion Data Lake + ECR Registry for API/Spark containers.

terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "project_name" {
  type    = string
  default = "intelligent-energy-genai"
}

provider "aws" {
  region = var.aws_region
}

resource "aws_s3_bucket" "energy_lake" {
  bucket = "${var.project_name}-medallion-lake"
}

resource "aws_s3_bucket_versioning" "lake_versioning" {
  bucket = aws_s3_bucket.energy_lake.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_ecr_repository" "api_repo" {
  name                 = "${var.project_name}-api"
  image_tag_mutability = "MUTABLE"
}
