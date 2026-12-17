#include <algorithm>
#include <cmath>
#include <vector>

// Each population has a value and an error state. Incoming predictions add.
// Matrices store target rows, with source columns. Symmetric feedback means
// backward weights equal the transpose under the same local update and decay.
extern "C" __declspec(dllexport)
void evolve(int populations, int edges, const int* offsets, const int* source,
            const int* target, const int* kind, const int* fixed, int steps,
            double activity_step, double weight_step, double weight_decay,
            double activity_decay, double* value, double* error,
            double* matrix, double* feedback, double* bias, int fit_bias, int batch) {
    const int width = offsets[populations];
    std::vector<int> incoming(width, 0);
    for (int e = 0; e < edges; ++e)
        for (int j = offsets[target[e]]; j < offsets[target[e]+1]; ++j) incoming[j] = 1;

    // Adjacent populations or a recurrent population can share units.
    int connections=0;
    for(int e=0;e<edges;++e)
        connections+=(offsets[target[e]+1]-offsets[target[e]])*(offsets[source[e]+1]-offsets[source[e]]);
    std::vector<double> activation(width), derivative(width), pred(width), correction(width);
    std::vector<double> dw(connections), db(width);
    for (int step = 0; step < steps; ++step) {
      if(weight_step) {
        std::fill(dw.begin(),dw.end(),0.);
        std::fill(db.begin(),db.end(),0.);
      }
      for(int sample=0;sample<batch;++sample) {
        double* x=value+sample*width;
        double* eps_state=error+sample*width;
        for (int p = 0; p < populations; ++p) {
            for (int i = offsets[p]; i < offsets[p+1]; ++i) {
                const double v = x[i];
                if (kind[p] == 1) {
                    activation[i] = std::tanh(v);
                    derivative[i] = 1.0 - activation[i]*activation[i];
                } else if (kind[p] == 2) {
                    activation[i] = std::max(0.0, v);
                    derivative[i] = v > 0;
                } else {
                    activation[i] = v;
                    derivative[i] = 1.0;
                }
                pred[i] = bias[i];
                correction[i] = 0;
            }
        }
        int k = 0;
        for (int e = 0; e < edges; ++e) {
            for (int j = offsets[target[e]]; j < offsets[target[e]+1]; ++j) {
                for (int i = offsets[source[e]]; i < offsets[source[e]+1]; ++i, ++k) {
                    const double w = matrix[k];
                    pred[j] += w * activation[i];
                    correction[i] += feedback[k] * eps_state[j];
                    if (weight_step != 0) dw[k] += eps_state[j] * activation[i];
                }
            }
        }
        for (int p = 0; p < populations; ++p) {
            for (int i = offsets[p]; i < offsets[p+1]; ++i) {
                const double eps = eps_state[i];
                const double old = x[i];
                if (!fixed[p]) {
                    x[i] += activity_step *
                        (derivative[i]*correction[i] - eps - activity_decay*old);
                }
                eps_state[i] = incoming[i] ? eps + activity_step*(old-pred[i]-eps) : 0;
                if (weight_step && fit_bias && incoming[i]) db[i] += eps;
            }
        }
      }
      if(weight_step) {
        for(int i=0;i<connections;++i) {
            const double local=dw[i]/batch;
            matrix[i]+=weight_step*(local-weight_decay*matrix[i]);
            feedback[i]+=weight_step*(local-weight_decay*feedback[i]);
        }
        if(fit_bias)
            for(int i=0;i<width;++i) bias[i]+=weight_step*db[i]/batch;
      }
    }
}
