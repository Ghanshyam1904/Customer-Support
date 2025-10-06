## Terraform — Quick Reference and FAQ

Terraform is an open-source Infrastructure as Code (IaC) tool by HashiCorp. It lets you define cloud and on-prem resources in declarative configuration files and then provision and manage those resources consistently.

Key concepts
- Configuration: human-readable files (HCL) that declare resources.
- Provider: a plugin that manages resources for a specific platform (AWS, Azure, GCP, etc.).
- State: a file that tracks the current infrastructure state so Terraform knows what changed.
- Plan: a preview of changes Terraform will make.
- Apply: the operation that enacts the planned changes.

Common commands
- `terraform init` — initialize working directory and download provider plugins.
- `terraform plan` — show proposed changes.
- `terraform apply` — apply changes to reach desired state.
- `terraform destroy` — remove managed infrastructure.

FAQ

Q: What language is used to write Terraform configurations?

A: Terraform uses HashiCorp Configuration Language (HCL) which is declarative and easy to read. JSON is also supported but less common.

Q: Where is the Terraform state stored?

A: By default, state is stored locally in a file named `terraform.tfstate`. For team usage you should use a remote backend (for example, S3 + DynamoDB locking for AWS, or Terraform Cloud) to share state and enable locking.

Q: What is a provider?

A: A provider is a plugin that enables Terraform to manage resources of a particular platform (for example, `aws` for Amazon Web Services or `azurerm` for Azure). You declare providers in configuration and Terraform downloads the plugin during `terraform init`.

Q: How do I avoid accidental destructive changes?

A: Always run `terraform plan` and review the plan before `apply`. Use remote state locking and access controls in CI. Use `-target` sparingly and consider using lifecycle rules like `prevent_destroy` on critical resources.

Q: Can Terraform manage multiple clouds?

A: Yes. You can configure multiple providers in the same configuration and manage resources across clouds from a single set of files.

Q: Is Terraform imperative or declarative?

A: Terraform is declarative — you describe the desired end state and Terraform figures out the actions to reach it.

Short example (AWS S3 bucket)

```hcl
provider "aws" {
  region = "us-east-1"
}

resource "aws_s3_bucket" "example" {
  bucket = "my-unique-bucket-name-12345"
  acl    = "private"
}
```

Best practices
- Keep state remote and locked for team use.
- Use modules to encapsulate reusable infra patterns.
- Version providers and Terraform CLI in CI.
- Avoid storing secrets in plain text; use secret managers.

Further reading
- https://www.terraform.io/docs/index.html
- https://learn.hashicorp.com/collections/terraform/aws
