from azure.ai.ml import MLClient, dsl, Input, Output
from azure.ai.ml.entities import CommandComponent
from azure.identity import DefaultAzureCredential
from pathlib import Path

# Connect
ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id="your subscription id",
    resource_group_name="rg-dp100",
    workspace_name="mlws-dp100"
)

# Register components dynamically
preprocess_component = CommandComponent(
    name="preprocess_component",
    description="Preprocess stroke data",
    command="python preprocess.py --input_data ${{inputs.input_data}} --output_data ${{outputs.output_data}}",
    inputs={"input_data": Input(type="uri_file")},
    outputs={"output_data": Output(type="uri_folder")},
    environment="azureml:stroke-env:1",
    code="./components"
)

train_component = CommandComponent(
    name="train_component",
    description="Train model",
    command="python train.py --training_data ${{inputs.training_data}} --model_output ${{outputs.model_output}}",
    inputs={"training_data": Input(type="uri_folder")},
    outputs={"model_output": Output(type="uri_folder")},
    environment="azureml:stroke-env:1",
    code="./components"
)

# Define pipeline
@dsl.pipeline(
    compute="Aml-Compute",
    description="Stroke prediction pipeline"
)
def stroke_pipeline(input_data):
    preprocess_step = preprocess_component(input_data=input_data)
    train_step = train_component(training_data=preprocess_step.outputs.output_data)
    return {"model": train_step.outputs.model_output}

# Create job
pipeline_job = stroke_pipeline(input_data=Input(path="azureml://your path to data on azure/stroke.csv", type="uri_file"))
pipeline_job = ml_client.jobs.create_or_update(pipeline_job)
print(f"Pipeline submitted: {pipeline_job.name}")
