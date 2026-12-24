import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def hse(predictions, targets):
    losses = []
    for i in range(len(predictions)):
        losses.append(0.5*(predictions[i]-targets[i])**2)
    return losses


def rnn_forward(inputs, wxh, whh, why, by, bh):

    h = 0.0

    hidden_states = []
    outputs = []
    loss = 0

    for x in inputs:

        h = sigmoid(wxh*x + whh*h + bh)

        y = sigmoid(why*h+by)

        hidden_states.append(h)
        outputs.append(y)

    return hidden_states, outputs

#calculate gradients for the weights
def rnn_backward(whh, why, inputs, hidden_states, targets, outputs):
    total_why_gradient = 0
    for i in range(len(outputs)):

        h = hidden_states[i]
        y = outputs[i]
        target = targets[i]

        dL_dy = y-target
        dy_dz = y*(1-y)
        dz_dwhy = h

        dL_dwhy = dL_dy * dy_dz * dz_dwhy

        total_why_gradient += dL_dwhy

    total_by_gradient = 0
    for i in range(len(outputs)):
        dL_dby = (outputs[i]-targets[i]) * outputs[i]*(1-outputs[i])
        total_by_gradient += dL_dby
        
    hidden_output_gradients = []
    for i in range(len(outputs)):

        h = hidden_states[i]
        y = outputs[i]
        target = targets[i]

        dL_dy = y-target
        dy_dz = y*(1-y)
        dz_dh = why

        dL_dh = dL_dy * dy_dz * dz_dh

        hidden_output_gradients.append(dL_dh)

    total_hidden_gradients = [0.0] * len(hidden_states)

    total_hidden_gradients[-1] = hidden_output_gradients[-1]

    for t in range(len(hidden_states)-2, -1, -1):

        next_h = hidden_states[t+1]

        dh_next_dh = next_h*(1-next_h)*whh

        future_contribution = total_hidden_gradients[t+1]*dh_next_dh

        total_hidden_gradients[t] = (future_contribution+hidden_output_gradients[t])

    deltas = []

    for t in range(len(hidden_states)):

        h = hidden_states[t]
        dL_dh = total_hidden_gradients[t]

        dh_dz = h*(1-h)

        delta = dL_dh * dh_dz

        deltas.append(delta)

    total_bh_gradient = sum(deltas)

    total_wxh_gradient = 0
    for t in range(len(inputs)):

        delta = deltas[t]
        x = inputs[t]

        dL_dwxh = delta*x

        total_wxh_gradient += dL_dwxh
        
    total_whh_gradient = 0
    for t in range(len(inputs)):
        delta = deltas[t]

        # Get the previous hidden state
        if t == 0:
            previous_h = 0.0
        else:
            previous_h = hidden_states[t-1]

        dL_dwhh = delta*previous_h

        total_whh_gradient += dL_dwhh

    return total_wxh_gradient, total_whh_gradient, total_why_gradient, total_by_gradient, total_bh_gradient

#update weights using the gradients and a learning rate
def update(wxh, whh, why, wxh_grad, whh_grad, why_grad, by_grad, bh_grad, lr=0.01):
    #new weights
    new_wxh = wxh - lr*wxh_grad 
    new_whh = whh - lr*whh_grad
    new_why = why - lr*why_grad

    #new biases
    new_by = by - lr*by_grad
    new_bh = bh - lr*bh_grad

    return new_wxh, new_whh, new_why, new_by, new_bh


def numerical_gradient_check(inputs, targets, wxh, whh, why, by, bh, epsilon=0.001):
    hidden_states, outputs = rnn_forward(inputs, wxh, whh, why, by, bh)
    wxh_grad, whh_grad, why_grad, by_grad, bh_grad = rnn_backward(whh, why, inputs, hidden_states, targets, outputs)

    wxh_plus = sum(hse(rnn_forward(inputs, wxh+epsilon, whh, why, by, bh)[1], targets))
    wxh_minus = sum(hse(rnn_forward(inputs, wxh-epsilon, whh, why, by, bh)[1], targets))
    num_wxh_grad = (wxh_plus-wxh_minus)/(2*epsilon)
    print("Numerical Wxh_grad v.s. Backprop Wxh_grad:", num_wxh_grad, "v.s.", wxh_grad)

    whh_plus = sum(hse(rnn_forward(inputs, wxh, whh+epsilon, why, by, bh)[1], targets))
    whh_minus = sum(hse(rnn_forward(inputs, wxh, whh-epsilon, why, by, bh)[1], targets))
    num_whh_grad = (whh_plus-whh_minus)/(2*epsilon)
    print("Numerical Whh_grad v.s. Backprop Whh_grad:", num_whh_grad, "v.s.", whh_grad)

    why_plus = sum(hse(rnn_forward(inputs, wxh, whh, why+epsilon, by, bh)[1], targets))
    why_minus = sum(hse(rnn_forward(inputs, wxh, whh, why-epsilon, by, bh)[1], targets))
    num_why_grad = (why_plus-why_minus)/(2*epsilon)
    print("Numerical Why_grad v.s. Backprop Why_grad:", num_why_grad, "v.s.", why_grad)

    by_plus = sum(hse(rnn_forward(inputs, wxh, whh, why, by+epsilon, bh)[1], targets))
    by_minus = sum(hse(rnn_forward(inputs, wxh, whh, why, by-epsilon, bh)[1], targets))
    num_by_grad = (by_plus-by_minus)/(2*epsilon)
    print("Numerical Why_grad v.s. Backprop Why_grad:", num_by_grad, "v.s.", by_grad)
    
    bh_plus = sum(hse(rnn_forward(inputs, wxh, whh, why, by, bh+epsilon)[1], targets))
    bh_minus = sum(hse(rnn_forward(inputs, wxh, whh, why, by, bh-epsilon)[1], targets))
    num_bh_grad = (bh_plus-bh_minus)/(2*epsilon)
    print("Numerical Why_grad v.s. Backprop Why_grad:", num_bh_grad, "v.s.", bh_grad)
    

inputs = [1.0, 0.0, 1.0]

#weights
wxh = 0.5
whh = 0.8
why = 1.0

#biases
by = 0
bh = 0

targets = [1.0, 0.0, 1.0]

epochs = 10000

initial_loss = 0
loss_at_500 = 0
final_loss = 0
for epoch in range(1, epochs+1):
    hidden_states, outputs = rnn_forward(inputs, wxh, whh, why, by, bh)

    #calculate losses
    if epoch == 1:
        initial_loss = sum(hse(outputs, targets))

    if epoch%500 == 0:
        print(f"Epoch {epoch}")
        losses = hse(outputs, targets)
        print("Outputs:", outputs)
        print("Weights:", wxh, whh, why)
        print("Biases:", by, bh)
        print("Loss:", sum(losses))

        if epoch == 500: loss_at_500 = sum(losses)
        if epoch == epochs: 
            final_loss = sum(losses)
            print("==" + "-"*16 + "==")
        else:
            print("-"*20)


    #backward pass and update
    wxh_grad, whh_grad, why_grad, by_grad, bh_grad = rnn_backward(
        whh, why, inputs, hidden_states, targets, outputs
        )

    wxh, whh, why, by, bh = update(
        wxh, whh, why, 
        wxh_grad, whh_grad, why_grad, 
        by_grad, bh_grad, lr=0.1
        )

print("Initial Loss:", initial_loss)
print("Loss At Epoch 500:", loss_at_500)
print("Final Loss:", final_loss)

print("----\n\n", "Numerical Gradient Check:", "\n\n----")

numerical_gradient_check(inputs, targets, wxh, whh, why, by, bh)