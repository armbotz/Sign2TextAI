# System Architecture

### V4 Cellular Data Pipeline (mermaid)
Visualizes the V4 Pipeline. Explicitly shows ArrowSourceBlock reading the generated Arrow file.

```mermaid
flowchart LR
    subgraph V4_New_Data [Path A: Processing New Data]
        Raw[FileSourceBlock] --> CSV[ASLMetadataBlock]
        CSV --> MP[MediaPipePoseBlock]
        MP --> Norm[WelfordScalerBlock]
        Norm --> Tok[SmolLMTokenizerBlock]
        Tok --> Write[ArrowSinkBlock]
    end

    subgraph V4_Fast_Track [Path B: Using V3 Data]
        Legacy[LegacyV3SourceBlock]
    end

    Write -- "Generated Arrow" --> V4Source[ArrowSourceBlock]
    
    V4Source --> Loader
    Legacy --> Loader

    Loader[RuntimeLoaderBlock] --> Probe[ThroughputProbeBlock]
    Probe --> Model
```

### Job Execution Sequence (mermaid)
Detailed timeline of a single job execution. Now explicitly shows the Runner querying Adapter length to initialize the DataLoader correctly.

```mermaid
sequenceDiagram
    actor User
    participant Sweep as Sweep/Scheduler
    participant Proc as DataProcessor
    participant Scan as ScanJob
    participant Runner as DeepLearningRunner
    participant Adapter as DataAdapter
    participant Loader as DataLoader
    participant Model as Model (Builder)

    User->>Sweep: Start sweep.py
    Sweep->>Sweep: Load Config
    
    %% Phase 1: Data Prep
    rect rgb(240, 248, 255)
        note right of Sweep: Lazy Data Prep
        Sweep->>Proc: Check .arrow exists?
        alt .arrow missing
            Sweep->>Proc: process(raw_path, out_path)
            Proc->>Proc: Parquet -> Arrow (MMAP)
        end
        
        Sweep->>Scan: Check stats.json exists?
        alt stats missing
            Sweep->>Scan: run(arrow_path)
            Scan->>Scan: Compute Mean/Std & Vocab
        end
    end

    %% Phase 2: Initialization
    rect rgb(255, 250, 240)
        note right of Sweep: Runtime Init
        Sweep->>Runner: init(config)
        Runner->>Adapter: init(arrow_path, stats_path, tokenizer_path)
        Adapter->>Adapter: Load MMAP, Scaler & Tokenizer
        
        Runner->>Adapter: len()
        Adapter-->>Runner: N Samples
        Runner->>Loader: init(adapter, sampler(N))
        
        Runner->>Model: build(config)
        activate Model
        Model->>Model: Dry Run (Dummy Input)
        Model-->>Runner: Model Instance (Initialized)
        deactivate Model
    end

    %% Phase 3: Sanity Check
    rect rgb(240, 255, 240)
        Runner->>Adapter: get_batch(0)
        Adapter-->>Runner: Batch Tensors
        Runner->>Runner: visualize_batch(batch)
        Runner->>User: Save sanity_check.gif
    end

    %% Phase 4: Training Loop
    loop Epochs
        Runner->>Loader: iter()
        Loader->>Adapter: get_items(indices)
        Adapter-->>Loader: Samples
        Loader->>Loader: collate_fn()
        Loader-->>Runner: Batch
        Runner->>Model: forward(batch)
        Model-->>Runner: Logits
        Runner->>Runner: Compute Loss
        Runner->>Runner: Backward & Step
    end
```

### Core Architecture Class Diagram (mermaid)
Shows the structural relationship between the components. Note how Processor and Adapter are separate but related by the artifacts they produce/consume.

```mermaid
classDiagram
    class Config {
        +DataConfig data
        +ModelConfig model
        +TrainingConfig training
    }

    class AbstractDataProcessor {
        <<Abstract>>
        +process(raw_path, output_path)
    }

    class ASLProcessor {
        +process() 
        -read_parquet_shards()
        -write_arrow_file()
    }

    class AbstractDataAdapter {
        <<Abstract>>
        +get_input_shape()
        +collate_fn()
    }

    class ASLDataAdapter {
        -arrow_table: pyarrow.Table
        -scaler: StandardScaler
        -tokenizer: BPETokenizer
        +__getitem__(idx)
    }

    class ScanJob {
        +run(arrow_path)
        -compute_welford_stats()
        -train_bpe()
    }

    class DeepLearningRunner {
        +model: nn.Module
        +adapter: DataAdapter
        +train()
        +validate()
    }

    Config --> DeepLearningRunner : configures
    AbstractDataProcessor <|-- ASLProcessor
    AbstractDataAdapter <|-- ASLDataAdapter
    DeepLearningRunner --> AbstractDataAdapter : uses
    ASLProcessor ..> ASLDataAdapter : produces .arrow for
    ScanJob ..> ASLDataAdapter : produces stats.json for
```
