/// Intermediate layers are written off the compiler pipeline.
///
/// Each intermediate layer of each pass has its own sink: one agent, started for
/// that layer, that renders and writes the layer's file or segment set and then
/// ends. Sinks are independent. None supervises another, none shares a queue, and
/// none runs on the pipeline's thread.
///
/// A stage starts a sink with a rendering over immutable values and continues.
/// The text is produced inside the sink, after the stage has moved on. The host
/// holds each sink as a value and waits on it once, before it reports its result.
/// A failed layer is returned by that wait and is never dropped.
module Core.IntermediateSinks

open System.IO

/// One file of a layer. A layer that is not segmented has one.
type Segment = {
    File: string
    Text: string
}

/// One layer that could not be rendered or written.
type SinkFailure = {
    Layer: string
    Reason: string
}

type private Message =
    | Write of render: (unit -> Segment list)
    | Await of AsyncReplyChannel<SinkFailure option>

/// The sink of one intermediate layer.
type Sink = private {
    Layer: string
    Agent: MailboxProcessor<Message>
}

let private writeLayer (directory: string) (layer: string) (render: unit -> Segment list) : SinkFailure option =
    try
        Directory.CreateDirectory directory |> ignore
        render () |> List.iter (fun segment -> File.WriteAllText(Path.Combine(directory, segment.File), segment.Text))
        None
    with error -> Some { Layer = layer; Reason = error.Message }

/// Start the sink of one layer. This returns at once; the layer is rendered and
/// written by the sink.
let startSegmented (directory: string) (layer: string) (render: unit -> Segment list) : Sink =
    let agent =
        MailboxProcessor.Start(fun inbox ->
            let rec written outcome = async {
                let! message = inbox.Receive()
                match message with
                | Await reply ->
                    reply.Reply outcome
                    return! written outcome
                | Write _ ->
                    return! written (Some { Layer = layer; Reason = "The layer was handed to its sink more than once." })
            }
            async {
                let! message = inbox.Receive()
                match message with
                | Write render -> return! written (writeLayer directory layer render)
                | Await reply -> reply.Reply (Some { Layer = layer; Reason = "The sink was awaited before its layer was handed to it." })
            })
    agent.Post (Write render)
    { Layer = layer; Agent = agent }

/// Start the sink of a layer that is one file, named as the layer.
let start (directory: string) (layer: string) (render: unit -> string) : Sink =
    startSegmented directory layer (fun () -> [ { File = layer; Text = render () } ])

/// Wait for one sink. `None` when its layer was written.
let await (sink: Sink) : SinkFailure option =
    sink.Agent.PostAndReply Await

/// Wait for each sink and return the layers that failed.
let awaitAll (sinks: Sink list) : SinkFailure list =
    sinks |> List.choose await
